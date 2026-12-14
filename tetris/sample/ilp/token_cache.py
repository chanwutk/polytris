"""
Refresh Gurobi's web-licence (WLS) token in the background, so that no solve meets a token renewal.

Gurobi 13.0.1 caches the WLS token in /var/tmp/.gurobi<version>-<licence id>.wlstoken, and every environment start
in the container reads it (~10 ms).  When the cached token reaches 90% of its 5-minute life (270 s after it was
fetched), the next solve renews it inside the optimize: a ~200 ms stall that ends a 0.1 s pruning solve with no
solution, so pruning keeps no tiles and the video comes out empty.

Deleting the cache file and starting an environment fetches a new token at once (~180-280 ms, the licence server's
reply) and restarts the 270 s clock; on ace (2026-12-13), with forced refreshes at 0, 240, and 480 s, no solve stalled
until 749.8 s.  TokenRefresher forces one whenever the token is REFRESH_AGE_S old, in a background thread: gurobipy
releases the GIL while it waits for the server (the waiting thread lost under 8 ms of each ~190 ms refresh).  A lock
keeps solves out while the cache is deleted and refetched, so no solve starts its environment without a token.

The cache's location and Gurobi re-reading it are undocumented, so this runs only on versions it was verified on
(VERIFIED_VERSIONS), read from the C library our Cython solve_ilp links; Dockerfile and requirements.txt pin them.
"""

import contextlib
import ctypes
import glob
import os
import threading
import time
from typing import Callable, Iterator

import gurobipy

# Gurobi versions on which deleting the cache was verified to force a new token and restart the renewal clock.
VERIFIED_VERSIONS = {(13, 0, 1)}
# Where Gurobi keeps the token cache.
CACHE_DIR = '/var/tmp'
# Where the container mounts the licence when GRB_LICENSE_FILE is unset (docker-compose.yml).
DEFAULT_LICENCE_FILE = '/opt/gurobi/gurobi.lic'
# Refresh once the token is this old: 30 s before the 270 s renewal, room for one solve and a slow refresh.
REFRESH_AGE_S = 240.0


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


def cache_path(version: tuple[int, int, int], licence: str, cache_dir: str = CACHE_DIR) -> str:
    """The path where Gurobi `version` caches licence `licence`'s WLS token."""
    return os.path.join(cache_dir, f'.gurobi{".".join(map(str, version))}-{licence}.wlstoken')


def wls_cache_path(version: tuple[int, int, int] | None = None, licence_file: str | None = None) -> str:
    """This container's token cache path; raises without a WLS licence or for an unverified Gurobi version."""
    licence = licence_id(licence_file)
    version = version or library_version()
    # Undocumented behaviour: only versions it was checked on.
    if version not in VERIFIED_VERSIONS:
        raise RuntimeError(f'Gurobi {".".join(map(str, version))}: refreshing the WLS token through its cache was '
                           f'verified only on {sorted(VERIFIED_VERSIONS)}; re-check that deleting the cache still '
                           f'forces a new token, then add the version to VERIFIED_VERSIONS in {__name__}')
    return cache_path(version, licence)


def fetch_token(path: str) -> None:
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


class TokenRefresher:
    """One per process that solves: wraps each solve, and refreshes the token in the background when it gets old."""

    def __init__(self, fetch: Callable[[], None], clock: Callable[[], float] = time.monotonic,
                 refresh_age_s: float = REFRESH_AGE_S):
        # Fetches a new token (fetch_token on this container's cache path; tests pass a fake).
        self._fetch = fetch
        self._clock = clock
        self._refresh_age_s = refresh_age_s
        # Held by a solve, and by a refresh from its start until its new token is cached.
        self._lock = threading.Lock()
        # When the current token's fetch started (None before the first); a refresh's error, raised by the next solve.
        self._fetched_at: float | None = None
        self._error: BaseException | None = None
        self._thread: threading.Thread | None = None

    @classmethod
    def for_this_container(cls) -> 'TokenRefresher':
        """A refresher for this container's WLS licence; raises without one or for an unverified Gurobi version."""
        path = wls_cache_path()
        return cls(lambda: fetch_token(path))

    @contextlib.contextmanager
    def solving(self) -> Iterator[None]:
        """Hold the lock around one solve; the first solve fetches a token first, and a failed refresh raises here."""
        # Waits for a refresh in progress, so the solve's environment start finds a token in the cache.
        with self._lock:
            # A background refresh that failed: the token may be stale, so stop instead of stalling silently.
            if self._error is not None:
                error, self._error = self._error, None
                raise RuntimeError(f'refreshing the Gurobi WLS token failed: {error!r}') from error
            # The process's first solve: fetch now, so the token's age is known from here on.
            if self._fetched_at is None:
                try:
                    self._refresh()
                except Exception as e:
                    raise RuntimeError(f'fetching the Gurobi WLS token failed: {e!r}') from e
            yield
        # After the solve, start a refresh if the token is old (outside the lock, which the refresh takes itself).
        self._maybe_refresh()

    def wait(self) -> None:
        """Wait for a background refresh to finish (tests, and shutdown)."""
        if self._thread is not None:
            self._thread.join()

    def _maybe_refresh(self) -> None:
        """Start a background refresh when the token is REFRESH_AGE_S old and none is running."""
        if self._fetched_at is None or self._clock() - self._fetched_at <= self._refresh_age_s:
            return
        # A refresh already holds the lock (or a solve does): nothing to start.
        if not self._lock.acquire(blocking=False):
            return
        # The thread releases the lock once the new token is cached.
        self._thread = threading.Thread(target=self._refresh_in_background, name='gurobi-token-refresh', daemon=True)
        self._thread.start()

    def _refresh_in_background(self) -> None:
        """The refresh thread: fetch, keep any error for the next solve, and release the lock either way."""
        try:
            self._refresh()
        except BaseException as e:  # noqa: BLE001 - raised by the next solve instead
            self._error = e
        finally:
            self._lock.release()

    def _refresh(self) -> None:
        """Fetch a new token; its age counts from the fetch's start (an overestimate, so refreshes come early)."""
        started = self._clock()
        self._fetch()
        self._fetched_at = started
