"""Refreshing Gurobi's WLS token through its cache (tetris/sample/ilp/wls_token.py): the licence and version checks,
the refresher's rule and background refresh, the prune stage's use, and live Gurobi."""

import os
import threading
import time
import types

import pytest

from tetris.sample.ilp import wls_token
from tetris.sample.ilp.wls_token import (MUST_REFRESH_AGE_S, REFRESH_AGE_S, VERIFIED_VERSIONS, WlsTokenRefresher, licence_id,
                                         this_token_cache_file, token_cache_file)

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


def test_the_cache_file_holds_the_version_and_licence_id():
    assert token_cache_file((13, 0, 1), '1234567', '/var/tmp') == '/var/tmp/.gurobi13.0.1-1234567.wlstoken'


def test_a_verified_version_gives_the_cache_file(tmp_path):
    assert this_token_cache_file(VERIFIED, write_licence(tmp_path, WLS)) == token_cache_file(VERIFIED, '1234567')


def test_an_unverified_version_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match=r'Gurobi 13\.0\.2: refreshing the WLS token through its cache was verified'):
        this_token_cache_file((13, 0, 2), write_licence(tmp_path, WLS))


def test_without_a_wls_licence_there_is_no_cache_file(tmp_path):
    with pytest.raises(RuntimeError, match='not a Gurobi WLS licence'):
        this_token_cache_file(VERIFIED, write_licence(tmp_path, 'TYPE=NAMED-USER\nLICENSEID=1\n'))


def test_a_missing_gurobi_home_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match='no libgurobi'):
        wls_token.library_version(str(tmp_path))


# ---------------------------------------------------------------- the refresher

class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class Fetch:
    """Records each fetch (and its thread) in a shared event list; can block on an event, take time, or fail."""

    def __init__(self, events, clock, takes_s=0.0, gate=None, fail=False):
        self.events, self.clock, self.takes_s, self.gate, self.fail = events, clock, takes_s, gate, fail

    def __call__(self):
        self.events.append(('fetch', self.clock.now, threading.current_thread() is threading.main_thread()))
        if self.gate is not None:
            assert self.gate.wait(5.0)
        self.clock.now += self.takes_s
        if self.fail:
            raise OSError('licence server unreachable')


@pytest.fixture
def setup():
    clock, events = Clock(), []
    return clock, events


def solve_once(refresher, events, clock):
    """One solve through the refresher; records it and returns its result."""
    return refresher.run(lambda x: events.append(('solve', clock.now)) or x * 2, 21)


def kinds(events):
    return [e[0] for e in events]


def test_run_returns_the_solves_result_and_passes_its_arguments(setup):
    clock, events = setup
    refresher = WlsTokenRefresher(Fetch(events, clock), clock)
    assert refresher.run(lambda a, b=0: a + b, 40, b=2) == 42


def test_the_first_solve_fetches_a_token_first_on_the_solving_thread(setup):
    clock, events = setup
    refresher = WlsTokenRefresher(Fetch(events, clock), clock)
    assert solve_once(refresher, events, clock) == 42
    assert events == [('fetch', 1000.0, True), ('solve', 1000.0)]


def test_no_refresh_until_the_token_is_past_the_refresh_age(setup):
    clock, events = setup
    refresher = WlsTokenRefresher(Fetch(events, clock), clock)
    solve_once(refresher, events, clock)
    clock.now = 1000.0 + REFRESH_AGE_S
    solve_once(refresher, events, clock)
    assert kinds(events) == ['fetch', 'solve', 'solve'] and refresher._pending_refresh is None


def test_past_the_refresh_age_the_refresh_runs_in_the_background_after_the_solve(setup):
    clock, events = setup
    refresher = WlsTokenRefresher(Fetch(events, clock), clock)
    solve_once(refresher, events, clock)
    clock.now = 1000.0 + REFRESH_AGE_S + 0.1
    solve_once(refresher, events, clock)
    refresher._pending_refresh.result(5.0)
    # After the solve, and not on the solving thread.
    assert kinds(events) == ['fetch', 'solve', 'solve', 'fetch'] and events[-1][2] is False


def test_the_age_counts_from_the_fetchs_start(setup):
    clock, events = setup
    # A slow fetch: its 0.3 s count toward the token's age.
    refresher = WlsTokenRefresher(Fetch(events, clock, takes_s=0.3), clock)
    solve_once(refresher, events, clock)
    clock.now = 1000.0 + REFRESH_AGE_S + 0.05
    solve_once(refresher, events, clock)
    refresher._pending_refresh.result(5.0)
    assert kinds(events)[-1] == 'fetch'


def test_the_next_solve_waits_for_the_background_refresh(setup):
    clock, events = setup
    gate = threading.Event()
    refresher = WlsTokenRefresher(Fetch(events, clock), clock)
    solve_once(refresher, events, clock)
    refresher._fetch = Fetch(events, clock, gate=gate)
    clock.now += REFRESH_AGE_S + 1
    # Returns while the refresh is still blocked: it runs in the background.
    solve_once(refresher, events, clock)
    assert not refresher._pending_refresh.done()
    # The next solve, in another thread so this one can release the refresh, does not start until it is done.
    done = threading.Event()
    waiter = threading.Thread(target=lambda: (solve_once(refresher, events, clock), done.set()))
    waiter.start()
    assert not done.wait(0.2)
    assert kinds(events).count('solve') == 2
    gate.set()
    assert done.wait(5.0)
    waiter.join()
    # The refresh's fetch came before the third solve.
    assert kinds(events) == ['fetch', 'solve', 'solve', 'fetch', 'solve']


def test_a_failed_background_refresh_fails_the_next_solve_then_later_solves_retry(setup):
    clock, events = setup
    refresher = WlsTokenRefresher(Fetch(events, clock), clock)
    solve_once(refresher, events, clock)
    refresher._fetch = Fetch(events, clock, fail=True)
    clock.now += REFRESH_AGE_S + 1
    solve_once(refresher, events, clock)
    with pytest.raises(RuntimeError, match=r"refreshing the Gurobi WLS token failed: OSError\('licence server unreachable'\)"):
        solve_once(refresher, events, clock)
    assert kinds(events).count('solve') == 2
    # Reported once; the next solve runs on the old token (not yet near renewal) and retries in the background.
    refresher._fetch = Fetch(events, clock)
    solve_once(refresher, events, clock)
    refresher._pending_refresh.result(5.0)
    assert kinds(events)[-2:] == ['solve', 'fetch'] and events[-1][2] is False


def test_a_failed_first_fetch_fails_that_solve(setup):
    clock, events = setup
    refresher = WlsTokenRefresher(Fetch(events, clock, fail=True), clock)
    with pytest.raises(RuntimeError, match=r"refreshing the Gurobi WLS token failed: OSError"):
        solve_once(refresher, events, clock)
    assert kinds(events) == ['fetch']


def test_after_an_idle_gap_the_solve_refreshes_before_it_runs(setup):
    clock, events = setup
    refresher = WlsTokenRefresher(Fetch(events, clock), clock)
    solve_once(refresher, events, clock)
    # The last solve saw a young token (no background refresh); then the worker sat idle until near the renewal.
    clock.now = 1000.0 + REFRESH_AGE_S - 10
    solve_once(refresher, events, clock)
    clock.now = 1000.0 + MUST_REFRESH_AGE_S + 0.1
    solve_once(refresher, events, clock)
    assert kinds(events) == ['fetch', 'solve', 'solve', 'fetch', 'solve'] and events[-2][2] is True


def test_between_the_two_ages_a_solve_runs_first_and_refreshes_after(setup):
    clock, events = setup
    refresher = WlsTokenRefresher(Fetch(events, clock), clock)
    solve_once(refresher, events, clock)
    # An idle gap that ended between the background and the synchronous ages: no wait before this solve.
    clock.now = 1000.0 + MUST_REFRESH_AGE_S
    solve_once(refresher, events, clock)
    refresher._pending_refresh.result(5.0)
    assert kinds(events) == ['fetch', 'solve', 'solve', 'fetch'] and events[-1][2] is False


def test_a_failed_solve_starts_no_refresh_and_raises_unchanged(setup):
    clock, events = setup
    refresher = WlsTokenRefresher(Fetch(events, clock), clock)
    solve_once(refresher, events, clock)
    clock.now += REFRESH_AGE_S + 1

    def boom():
        raise ValueError('bad grid')

    with pytest.raises(ValueError, match='bad grid'):
        refresher.run(boom)
    assert refresher._pending_refresh is None


# ---------------------------------------------------------------- the prune stage

def test_the_prune_stage_solves_through_the_refresher(monkeypatch):
    import numpy as np
    from execution import stages
    calls = []
    # Stand in for the refresher, recording that the stage's solve went through it.
    monkeypatch.setattr(stages, 'run_with_fresh_wls_token', lambda solve, *a, **k: calls.append(solve) or solve(*a, **k))
    monkeypatch.setattr(stages, 'solve_ilp', lambda *a, **k: (_ for _ in ()).throw(ValueError('reached solve_ilp')))
    scores = np.full((1, 2, 2), 255, dtype=np.uint8)
    # prune reads only the video's name from the decoded frames.
    classified = stages.Classified(types.SimpleNamespace(video='v.mp4'), scores)
    with pytest.raises(ValueError, match='v.mp4: reached solve_ilp'):
        stages.prune({'distance': np.ones((2, 2)), 'relevance_threshold': 0.5}, classified)
    assert calls == [stages.solve_ilp]


# ---------------------------------------------------------------- live Gurobi (the container)

def test_the_c_library_and_gurobipy_are_the_verified_version():
    import gurobipy
    assert wls_token.library_version() in VERIFIED_VERSIONS
    assert tuple(gurobipy.gurobi.version()) == wls_token.library_version()


def test_a_real_refetch_replaces_the_cached_token():
    path = this_token_cache_file()
    wls_token.refetch_token(path)
    first = os.stat(path).st_mtime_ns
    time.sleep(0.05)
    wls_token.refetch_token(path)
    # Deleted and written again: a new token, not the old one.
    assert os.path.isfile(path) and os.stat(path).st_mtime_ns > first
