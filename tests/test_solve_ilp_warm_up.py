"""solve_ilp runs one warm-up solve per process before its first real one, so the first GRBoptimize's occasional stall
(~200 ms, which ended a 0.1 s solve with no solution) never lands on a real instance."""

import pytest

from tetris.sample.ilp.c import gurobi
from tests.test_solve_ilp_errors import small_instance

OPTIMAL = 2


@pytest.fixture
def calls(monkeypatch):
    """A fresh process's state, with every inner solve recorded as (instance, time limit)."""
    monkeypatch.setattr(gurobi, '_warmed_up', False)
    real = gurobi._solve_ilp
    seen = []

    def recording(*args, time_limit_seconds):
        seen.append((args, time_limit_seconds))
        return real(*args, time_limit_seconds=time_limit_seconds)

    monkeypatch.setattr(gurobi, '_solve_ilp', recording)
    return seen


def test_the_first_solve_in_a_process_warms_up_first_and_later_ones_do_not(calls):
    tile_ids, lengths, distance = small_instance()
    first = gurobi.solve_ilp(tile_ids, lengths, distance, 3, 3, time_limit_seconds=0.1)
    second = gurobi.solve_ilp(tile_ids, lengths, distance, 3, 3, time_limit_seconds=0.1)
    # Warm-up (its own instance, the generous limit), then the two real solves with the caller's limit.
    assert [limit for _, limit in calls] == [gurobi.WARM_UP_TIME_LIMIT_S, 0.1, 0.1]
    assert calls[0][0][3:] == (2, 2) and calls[1][0][0] is tile_ids
    # The real solves are unaffected by the warm-up.
    assert first.status == second.status == OPTIMAL and first.selected == second.selected


def test_the_real_result_is_the_one_returned_not_the_warm_up(calls):
    tile_ids, lengths, distance = small_instance()
    result = gurobi.solve_ilp(tile_ids, lengths, distance, 3, 3, time_limit_seconds=60)
    unwarmed = gurobi._solve_ilp(tile_ids, lengths, distance, 3, 3, time_limit_seconds=60)
    assert result.selected == unwarmed.selected and result.status == OPTIMAL


def test_the_warm_up_instance_is_a_real_choice_that_solves_optimally():
    tile_ids, lengths, distance, h, w = gurobi.warm_up_instance()
    result = gurobi._solve_ilp(tile_ids, lengths, distance, h, w, time_limit_seconds=60)
    assert result.status == OPTIMAL
    # Not presolved to all or nothing: first and last frames are forced, a middle one is skippable.
    assert 0 < len(result.selected) < 16


def test_a_failed_warm_up_raises_and_the_next_call_warms_up_again(monkeypatch):
    monkeypatch.setattr(gurobi, '_warmed_up', False)
    real = gurobi._solve_ilp
    attempts = []

    def failing_once(*args, time_limit_seconds):
        attempts.append(time_limit_seconds)
        if len(attempts) == 1:
            raise RuntimeError('GRBstartenv (check the Gurobi license) failed (Gurobi error 10009): licence refused')
        return real(*args, time_limit_seconds=time_limit_seconds)

    monkeypatch.setattr(gurobi, '_solve_ilp', failing_once)
    tile_ids, lengths, distance = small_instance()
    with pytest.raises(RuntimeError, match='GRBstartenv'):
        gurobi.solve_ilp(tile_ids, lengths, distance, 3, 3, time_limit_seconds=0.1)
    # The process is still not warmed up, so the next call warms up, then solves.
    result = gurobi.solve_ilp(tile_ids, lengths, distance, 3, 3, time_limit_seconds=0.1)
    assert attempts == [gurobi.WARM_UP_TIME_LIMIT_S, gurobi.WARM_UP_TIME_LIMIT_S, 0.1]
    assert result.status == OPTIMAL
