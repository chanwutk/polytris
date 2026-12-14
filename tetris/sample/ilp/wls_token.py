"""
Refresh Gurobi's web-licence (WLS) token in the background, so that no solve meets a token renewal.

Gurobi 13.0.1 caches the WLS token in /var/tmp/.gurobi<version>-<licence id>.wlstoken, and every environment start
in the container reads it (~10 ms).  When the cached token reaches 90% of its 5-minute life (270 s after it was
fetched), the next solve renews it inside the optimize: a ~200 ms stall that ends a 0.1 s pruning solve with no
solution, so pruning keeps no tiles and the video comes out empty.

Deleting the cache file and starting an environment fetches a new token at once (~180-280 ms, the licence server's
reply) and restarts the 270 s clock; on ace (2026-12-13), with forced refreshes at 0, 240, and 480 s, no solve stalled
until 749.8 s.  run_with_fresh_wls_token runs each solve so: once the token is REFRESH_AGE_S old, it refetches one in a
background thread after the solve (gurobipy releases the GIL while it waits for the server: the solving thread lost
under 8 ms of each ~190 ms refresh), and the next solve waits for that refetch, so no solve starts its environment
while the cache is empty.  A solve that finds the token MUST_REFRESH_AGE_S old (after an idle gap) refetches first.

The cache's location and Gurobi re-reading it are undocumented, so this runs only on versions it was verified on
(VERIFIED_VERSIONS), read from the C library our Cython solve_ilp links; Dockerfile and requirements.txt pin them.
"""

import ctypes
import functools
import glob
import math
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable, TypeVar

import gurobipy

# Gurobi versions on which deleting the cache was verified to force a new token and restart the renewal clock.
VERIFIED_VERSIONS = {(13, 0, 1)}
# Where Gurobi keeps the token cache.
CACHE_DIR = '/var/tmp'
# Where the container mounts the licence when GRB_LICENSE_FILE is unset (docker-compose.yml).
DEFAULT_LICENCE_FILE = '/opt/gurobi/gurobi.lic'
# After a solve, refresh in the background once the token is this old: 30 s before Gurobi's 270 s renewal.
REFRESH_AGE_S = 240.0
# Before a solve, refresh synchronously once the token is this old (an idle gap since the last solve, so no background
# refresh started in time): 10 s before the renewal, far more than one 0.1 s solve.
MUST_REFRESH_AGE_S = 260.0

# A solve's result.
T = TypeVar('T')


def library_version(gurobi_home: str | None = None) -> tuple[int, int, int]:
    """The Gurobi C library's version (major, minor, technical), as GRBversion reports it."""
    home = gurobi_home or os.environ.get('GUROBI_HOME', '')
    # The full library, as setup.py links it (not libgurobi<ver>_light.so).
    libraries = sorted(p for p in glob.glob(os.path.join(home, 'lib', 'libgurobi[0-9]*.so')) if '_light' not in p)
    if not libraries:
        raise RuntimeError(f'no libgurobi[0-9]*.so under GUROBI_HOME={home!r}')
    # GRBversion writes the three parts through pointers.
    parts = [ctypes.c_int() for _ in range(3)]
    ctypes.CDLL(libraries[-1]).GRBversion(*(ctypes.byref(p) for p in parts))
    return tuple(p.value for p in parts)


def licence_id(licence_file: str | None = None) -> str:
    """The WLS licence's LICENSEID; raises for any other licence kind, and never logs the file's contents."""
    path = licence_file or os.environ.get('GRB_LICENSE_FILE') or DEFAULT_LICENCE_FILE
    if not os.path.isfile(path):
        raise RuntimeError(f'no Gurobi licence file at {path} (set GRB_LICENSE_FILE)')
    with open(path) as f:
        lines = f.read().splitlines()
    # Only a WLS licence has an access id; the pipeline is set up for WLS only (docker-compose.yml mounts one).
    if not any(line.startswith('WLSACCESSID') for line in lines):
        raise RuntimeError(f'{path}: not a Gurobi WLS licence (no WLSACCESSID); the token refresh needs one')
    ids = [line.split('=', 1)[1].strip() for line in lines if line.startswith('LICENSEID')]
    if len(ids) != 1 or not ids[0].isdigit():
        raise RuntimeError(f'{path}: expected one numeric LICENSEID in a WLS licence')
    return ids[0]


def token_cache_file(version: tuple[int, int, int], licence: str, cache_dir: str = CACHE_DIR) -> str:
    """The path where Gurobi `version` caches licence `licence`'s WLS token."""
    return os.path.join(cache_dir, f'.gurobi{".".join(map(str, version))}-{licence}.wlstoken')


def this_token_cache_file(version: tuple[int, int, int] | None = None, licence_file: str | None = None) -> str:
    """This container's token cache file; raises without a WLS licence or for an unverified Gurobi version."""
    licence = licence_id(licence_file)
    version = version or library_version()
    # Undocumented behaviour: only versions it was checked on.
    if version not in VERIFIED_VERSIONS:
        raise RuntimeError(f'Gurobi {".".join(map(str, version))}: refreshing the WLS token through its cache was '
                           f'verified only on {sorted(VERIFIED_VERSIONS)}; re-check that deleting the cache still '
                           f'forces a new token, then add the version to VERIFIED_VERSIONS in {__name__}')
    return token_cache_file(version, licence)


def refetch_token(path: str) -> None:
    """Delete the cached token and start an environment, which fetches a new token and caches it."""
    # No cached token, so the start below must fetch one.
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    # Quiet the banner; start() returns once the new token is fetched and cached.
    env = gurobipy.Env(empty=True)
    env.setParam('OutputFlag', 0)
    env.start()
    env.dispose()


class WlsTokenRefresher:
    """Runs one thread's Gurobi solves, refreshing the WLS token in the background when it gets old.

    One per process (run_with_fresh_wls_token): every refresher deletes the same container-wide cache file.  run() is
    called from one thread only (the prune worker's); a second solving thread would race the pending refresh.
    """

    def __init__(self, fetch: Callable[[], None], clock: Callable[[], float] = time.monotonic):
        # Fetches a new token (refetch_token on this container's cache file; tests pass a fake).
        self._fetch = fetch
        self._clock = clock
        # One reused thread for the background refetches.
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='gurobi-token-refresh')
        # The background refresh started after the last solve, if any.
        self._pending_refresh: Future | None = None
        # When the current token's fetch started; no token yet, so the first solve refreshes before it runs.
        self._token_fetched_at = -math.inf

    def run(self, solve: Callable[..., T], *args, **kwargs) -> T:
        """solve(*args, **kwargs) with a fresh token: never during a refetch, and never past the token's renewal age."""
        self._before_solve()
        result = solve(*args, **kwargs)
        # Only after a solve that returned: a failed solve fails the worker anyway.
        self._after_solve()
        return result

    def _before_solve(self) -> None:
        """Wait for the background refresh (raising its error), then refresh now if the token is about to renew."""
        try:
            # The refresh started after the last solve: wait for its token, and raise if it failed.
            if self._pending_refresh is not None:
                pending, self._pending_refresh = self._pending_refresh, None
                pending.result()
            # No token yet (the first solve), or an idle gap left it close to Gurobi's renewal: refresh before solving.
            if self._token_age() > MUST_REFRESH_AGE_S:
                self._refresh()
        except Exception as e:
            # A RuntimeError, so the prune stage names the video.
            raise RuntimeError(f'refreshing the Gurobi WLS token failed: {e!r}') from e

    def _after_solve(self) -> None:
        """Start a background refresh if the token got old during this solve; the next solve waits for it."""
        if self._token_age() > REFRESH_AGE_S:
            self._pending_refresh = self._pool.submit(self._refresh)

    def _token_age(self) -> float:
        """Seconds since the current token's fetch started (infinite before the first)."""
        return self._clock() - self._token_fetched_at

    def _refresh(self) -> None:
        """Fetch a new token; its age counts from the fetch's start (an overestimate, so refreshes come early)."""
        started = self._clock()
        self._fetch()
        self._token_fetched_at = started


@functools.cache
def _this_process() -> WlsTokenRefresher:
    """This process's one refresher, made at its first solve (not at import: every process imports this module, and
    the refresher needs a WLS licence)."""
    path = this_token_cache_file()
    return WlsTokenRefresher(lambda: refetch_token(path))


def run_with_fresh_wls_token(solve: Callable[..., T], *args, **kwargs) -> T:
    """Run one Gurobi solve so that it never meets a WLS token renewal (see the module docstring)."""
    return _this_process().run(solve, *args, **kwargs)
