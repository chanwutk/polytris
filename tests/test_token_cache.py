"""Refreshing Gurobi's WLS token through its cache (tetris/sample/ilp/token_cache.py): the licence and version checks,
the refresher's rule and lock, the prune stage's use, and live Gurobi."""

import os
import threading
import time

import pytest

from tetris.sample.ilp import token_cache
from tetris.sample.ilp.token_cache import (REFRESH_AGE_S, VERIFIED_VERSIONS, TokenRefresher, cache_path, licence_id,
                                           wls_cache_path)

VERIFIED = next(iter(VERIFIED_VERSIONS))
WLS = 'WLSACCESSID=00000000-aaaa\nWLSSECRET=00000000-bbbb\nLICENSEID=1234567\n'


def write_licence(tmp_path, text: str) -> str:
    path = tmp_path / 'gurobi.lic'
    path.write_text(text)
    return str(path)


# ---------------------------------------------------------------- the licence id and the cache path

def test_a_wls_licence_gives_its_licence_id(tmp_path):
    assert licence_id(write_licence(tmp_path, WLS)) == '1234567'


def test_a_licence_without_wls_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match=r'not a Gurobi WLS licence \(no WLSACCESSID\)'):
        licence_id(write_licence(tmp_path, 'TYPE=NAMED-USER\nLICENSEID=1234567\n'))


@pytest.mark.parametrize('text', ['WLSACCESSID=x\n', 'WLSACCESSID=x\nLICENSEID=12a\n',
                                  'WLSACCESSID=x\nLICENSEID=1\nLICENSEID=2\n'])
def test_a_wls_licence_without_one_numeric_id_is_refused_without_echoing_it(tmp_path, text):
    with pytest.raises(RuntimeError, match='expected one numeric LICENSEID') as e:
        licence_id(write_licence(tmp_path, text))
    assert 'WLSACCESSID=' not in str(e.value)


def test_a_missing_licence_file_is_refused(tmp_path, monkeypatch):
    monkeypatch.delenv('GRB_LICENSE_FILE', raising=False)
    with pytest.raises(RuntimeError, match='no Gurobi licence file'):
        licence_id(str(tmp_path / 'absent.lic'))


def test_grb_license_file_is_read_when_no_file_is_given(tmp_path, monkeypatch):
    monkeypatch.setenv('GRB_LICENSE_FILE', write_licence(tmp_path, WLS))
    assert licence_id() == '1234567'


def test_the_cache_path_holds_the_version_and_licence_id():
    assert cache_path((13, 0, 1), '1234567', '/var/tmp') == '/var/tmp/.gurobi13.0.1-1234567.wlstoken'


def test_a_verified_version_gives_the_cache_path(tmp_path):
    assert wls_cache_path(VERIFIED, write_licence(tmp_path, WLS)) == cache_path(VERIFIED, '1234567')


def test_an_unverified_version_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match=r'Gurobi 13\.0\.2: refreshing the WLS token through its cache was verified'):
        wls_cache_path((13, 0, 2), write_licence(tmp_path, WLS))


def test_without_a_wls_licence_there_is_no_cache_path(tmp_path):
    with pytest.raises(RuntimeError, match='not a Gurobi WLS licence'):
        wls_cache_path(VERIFIED, write_licence(tmp_path, 'TYPE=NAMED-USER\nLICENSEID=1\n'))


def test_a_missing_gurobi_home_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match='no libgurobi'):
        token_cache.library_version(str(tmp_path))


# ---------------------------------------------------------------- the refresher

class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class Fetch:
    """Records each fetch in a shared event list; can advance the clock, block on an event, or fail."""

    def __init__(self, events, clock, takes_s=0.0, gate=None, fail=False):
        self.events, self.clock, self.takes_s, self.gate, self.fail = events, clock, takes_s, gate, fail

    def __call__(self):
        self.events.append(('fetch', self.clock.now))
        if self.gate is not None:
            self.gate.wait(5.0)
        self.clock.now += self.takes_s
        if self.fail:
            raise OSError('licence server unreachable')


@pytest.fixture
def setup():
    clock, events = Clock(), []
    return clock, events


def solve(refresher, events, clock):
    with refresher.solving():
        events.append(('solve', clock.now))
    refresher.wait()


def test_the_first_solve_fetches_a_token_before_it_runs(setup):
    clock, events = setup
    refresher = TokenRefresher(Fetch(events, clock), clock)
    solve(refresher, events, clock)
    assert events == [('fetch', 1000.0), ('solve', 1000.0)]


def test_no_refresh_until_the_token_is_past_the_refresh_age(setup):
    clock, events = setup
    refresher = TokenRefresher(Fetch(events, clock), clock)
    solve(refresher, events, clock)
    clock.now = 1000.0 + REFRESH_AGE_S
    solve(refresher, events, clock)
    assert [e[0] for e in events] == ['fetch', 'solve', 'solve']
    clock.now = 1000.0 + REFRESH_AGE_S + 0.1
    solve(refresher, events, clock)
    # The refresh comes after the solve, not before it.
    assert [e[0] for e in events] == ['fetch', 'solve', 'solve', 'solve', 'fetch']


def test_the_age_counts_from_the_fetchs_start(setup):
    clock, events = setup
    # A slow fetch: its 0.3 s count toward the token's age.
    refresher = TokenRefresher(Fetch(events, clock, takes_s=0.3), clock)
    solve(refresher, events, clock)
    clock.now = 1000.0 + REFRESH_AGE_S + 0.05
    solve(refresher, events, clock)
    assert [e[0] for e in events][-1] == 'fetch'


def test_the_refresh_runs_in_the_background_and_a_solve_waits_for_it(setup):
    clock, events = setup
    gate = threading.Event()
    refresher = TokenRefresher(Fetch(events, clock), clock)
    solve(refresher, events, clock)
    refresher._fetch = Fetch(events, clock, gate=gate)
    clock.now += REFRESH_AGE_S + 1
    # The solve returns while the refresh is still blocked: it ran in the background.
    with refresher.solving():
        pass
    # The refresh thread has started its fetch and is blocked in it.
    deadline = time.monotonic() + 5.0
    while events[-1][0] != 'fetch':
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert refresher._thread.is_alive()
    # A solve that arrives now waits for the refresh's lock.
    entered = threading.Event()

    def next_solve():
        with refresher.solving():
            entered.set()

    waiter = threading.Thread(target=next_solve)
    waiter.start()
    assert not entered.wait(0.2)
    gate.set()
    assert entered.wait(5.0)
    waiter.join()


def test_only_one_refresh_runs_at_a_time(setup):
    clock, events = setup
    gate = threading.Event()
    refresher = TokenRefresher(Fetch(events, clock), clock)
    solve(refresher, events, clock)
    refresher._fetch = Fetch(events, clock, gate=gate)
    clock.now += REFRESH_AGE_S + 1
    with refresher.solving():
        pass
    # The lock is held by the refresh, so another check starts nothing.
    refresher._maybe_refresh()
    gate.set()
    refresher.wait()
    assert [e[0] for e in events].count('fetch') == 2


def test_a_failed_refresh_fails_the_next_solve_then_clears(setup):
    clock, events = setup
    refresher = TokenRefresher(Fetch(events, clock), clock)
    solve(refresher, events, clock)
    refresher._fetch = Fetch(events, clock, fail=True)
    clock.now += REFRESH_AGE_S + 1
    solve(refresher, events, clock)
    with pytest.raises(RuntimeError, match=r"refreshing the Gurobi WLS token failed: OSError\('licence server unreachable'\)"):
        with refresher.solving():
            events.append(('never', clock.now))
    assert ('never', clock.now) not in events
    # Reported once; the lock was released, so later solves still run (and retry the refresh).
    refresher._fetch = Fetch(events, clock)
    solve(refresher, events, clock)
    assert events[-1][0] == 'fetch' and events[-2][0] == 'solve'


def test_a_failed_first_fetch_fails_that_solve(setup):
    clock, events = setup
    refresher = TokenRefresher(Fetch(events, clock, fail=True), clock)
    with pytest.raises(RuntimeError, match=r"fetching the Gurobi WLS token failed: OSError\('licence server unreachable'\)"):
        with refresher.solving():
            events.append(('never', clock.now))
    assert [e[0] for e in events] == ['fetch']


# ---------------------------------------------------------------- the prune stage

def test_the_prune_stage_solves_holding_the_token_lock(monkeypatch, setup):
    from execution import stages
    clock, events = setup
    refresher = TokenRefresher(Fetch(events, clock), clock)
    monkeypatch.setattr(stages, 'token_refresher', lambda: refresher)

    def fake_solve(*args, **kwargs):
        # The lock is held during the solve.
        events.append(('solve', refresher._lock.locked()))
        return 'result'

    monkeypatch.setattr(stages, 'solve_ilp', fake_solve)
    assert stages.solve_with_fresh_token(1, time_limit_seconds=0.1) == 'result'
    assert events == [('fetch', 1000.0), ('solve', True)]


# ---------------------------------------------------------------- live Gurobi (the container)

def test_the_c_library_and_gurobipy_are_the_verified_version():
    import gurobipy
    assert token_cache.library_version() in VERIFIED_VERSIONS
    assert tuple(gurobipy.gurobi.version()) == token_cache.library_version()


def test_a_real_refresh_replaces_the_cached_token():
    path = wls_cache_path()
    token_cache.fetch_token(path)
    first = os.stat(path).st_mtime_ns
    time.sleep(0.05)
    token_cache.fetch_token(path)
    # Deleted and written again: a new token, not the old one.
    assert os.path.isfile(path) and os.stat(path).st_mtime_ns > first
