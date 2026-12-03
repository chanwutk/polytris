"""solve_ilp retries once a solve that its time limit ended with no solution: a web-licensed Gurobi renews its token
inside a running GRBoptimize every 270 s, a ~200 ms stall that used to end a 0.1 s solve empty and drop the video."""

import pytest

from tetris.sample.ilp.c import gurobi
from tetris.sample.ilp.gurobi import ILPResult, check_solved
from tests.test_solve_ilp_errors import small_instance

OPTIMAL, INFEASIBLE, TIME_LIMIT = 2, 3, 9


def result_with(status, sol_count, selected=frozenset(), build_ms=1.0, solve_ms=2.0) -> ILPResult:
    return ILPResult(selected=set(selected), build_ms=build_ms, solve_ms=solve_ms, status=status, sol_count=sol_count)


@pytest.fixture
def scripted(monkeypatch):
    """Make _solve_ilp return the given results in order, recording each attempt's time limit."""
    limits = []

    def install(*results):
        queue = list(results)

        def fake(*args, time_limit_seconds):
            limits.append(time_limit_seconds)
            return queue.pop(0)

        monkeypatch.setattr(gurobi, '_solve_ilp', fake)
        return limits

    return install


def solve():
    tile_ids, lengths, distance = small_instance()
    return gurobi.solve_ilp(tile_ids, lengths, distance, 3, 3, time_limit_seconds=0.1)


def test_a_stalled_solve_is_retried_once_with_the_same_limit_and_its_time_still_counts(scripted):
    limits = scripted(result_with(TIME_LIMIT, 0, build_ms=5.0, solve_ms=201.0),
                      result_with(OPTIMAL, 1, {(0, 0)}, build_ms=4.0, solve_ms=9.0))
    result = solve()
    assert limits == [0.1, 0.1]
    # The retry's selection and status, with both attempts' time.
    assert result.selected == {(0, 0)} and result.status == OPTIMAL and result.sol_count == 1
    assert (result.build_ms, result.solve_ms) == (9.0, 210.0)


@pytest.mark.parametrize('status, sol_count', [(OPTIMAL, 1), (TIME_LIMIT, 1), (TIME_LIMIT, 4), (INFEASIBLE, 0)])
def test_any_other_outcome_is_returned_without_a_retry(scripted, status, sol_count):
    first = result_with(status, sol_count, {(1, 2)})
    limits = scripted(first)
    assert solve() is first and limits == [0.1]


def test_a_retry_that_also_finds_nothing_is_returned_and_check_solved_refuses_it(scripted):
    limits = scripted(result_with(TIME_LIMIT, 0), result_with(TIME_LIMIT, 0))
    result = solve()
    # Exactly one retry, never a loop.
    assert limits == [0.1, 0.1] and result.status == TIME_LIMIT and result.sol_count == 0
    with pytest.raises(RuntimeError, match=r'TIME_LIMIT\) and 0 solutions'):
        check_solved(result, 'va00.mp4')


def test_an_unstalled_real_solve_is_the_single_solve_unchanged():
    tile_ids, lengths, distance = small_instance()
    wrapped = gurobi.solve_ilp(tile_ids, lengths, distance, 3, 3, time_limit_seconds=60)
    single = gurobi._solve_ilp(tile_ids, lengths, distance, 3, 3, time_limit_seconds=60)
    assert wrapped.status == single.status == OPTIMAL and wrapped.selected == single.selected
