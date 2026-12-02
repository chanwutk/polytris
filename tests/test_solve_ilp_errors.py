"""A failed Gurobi call raises (the C solver used to ignore it and return an empty selection), and check_solved refuses
any solve whose selection cannot be used; prune_scores applies it, so a video is never silently dropped."""

import random
from types import SimpleNamespace

import numpy as np
import pytest

from execution import operators as ops
from execution import stages
from tetris.sample.ilp.c.gurobi import solve_ilp as solve_ilp_c
from tetris.sample.ilp.gurobi import ILPResult, check_solved
from tests.test_solve_ilp_compare import make_random_instance

OPTIMAL, INFEASIBLE, TIME_LIMIT, INTERRUPTED = 2, 3, 9, 11


def small_instance(seed: int = 0):
    return make_random_instance(8, 3, 3, 0.6, 3, 5, 3.0, random.Random(seed))


# ---------------------------------------------------------------- the C solver

def test_a_gurobi_call_gurobi_rejects_raises_with_its_code_and_message():
    tile_ids, lengths, distance = small_instance()
    # Gurobi refuses a negative TimeLimit: the same check and cleanup path as any other failed call.
    with pytest.raises(RuntimeError, match=r'GRBsetdblparam\(TimeLimit\) failed \(Gurobi error \d+\): \S'):
        solve_ilp_c(tile_ids, lengths, distance, 3, 3, time_limit_seconds=-1.0)


def test_failed_solves_leave_nothing_behind_for_the_next_one():
    tile_ids, lengths, distance = small_instance()
    # Many failures in a row (each frees its buffers, model, and environment), then a normal solve still works.
    for _ in range(50):
        with pytest.raises(RuntimeError):
            solve_ilp_c(tile_ids, lengths, distance, 3, 3, time_limit_seconds=-1.0)
    result = solve_ilp_c(tile_ids, lengths, distance, 3, 3, time_limit_seconds=60)
    assert result.status == OPTIMAL and result.sol_count >= 1


# ---------------------------------------------------------------- check_solved

def result_with(status, sol_count) -> ILPResult:
    return ILPResult(selected=set(), build_ms=1.0, solve_ms=1.0, status=status, sol_count=sol_count)


@pytest.mark.parametrize('status, sol_count', [(OPTIMAL, 1), (TIME_LIMIT, 1), (TIME_LIMIT, 3)])
def test_an_optimal_or_time_limited_solve_with_a_solution_is_usable(status, sol_count):
    check_solved(result_with(status, sol_count), 'va00.mp4')


@pytest.mark.parametrize('status, sol_count, name', [
    (TIME_LIMIT, 0, 'TIME_LIMIT'),       # stopped before any solution: the bug's case
    (TIME_LIMIT, None, 'TIME_LIMIT'),    # no count reported
    (INFEASIBLE, 0, 'INFEASIBLE'),
    (INTERRUPTED, 1, 'INTERRUPTED'),
    (99, 1, 'unknown'),
    (None, None, 'missing'),
])
def test_any_other_outcome_is_refused_naming_the_video_and_status(status, sol_count, name):
    with pytest.raises(RuntimeError, match=rf'va00.mp4: the pruning ILP ended with status {status} \({name}\)'):
        check_solved(result_with(status, sol_count), 'va00.mp4')


# ---------------------------------------------------------------- execution's prune

def scores_and_distance():
    """Two frames of a 2x3 grid with relevant tiles, and a permissive sampling distance."""
    scores = np.zeros((2, 2, 3), dtype=np.uint8)
    scores[:, 0, :2] = 255
    return scores, np.full((2, 3), 2.0)


def test_prune_scores_refuses_a_solve_without_a_solution_instead_of_returning_empty_grids(monkeypatch):
    monkeypatch.setattr(ops, 'solve_ilp', lambda *args, **kwargs: result_with(TIME_LIMIT, 0))
    scores, distance = scores_and_distance()
    with pytest.raises(RuntimeError, match=r'pruning: the pruning ILP ended with status 9 \(TIME_LIMIT\) and 0 solutions'):
        ops.prune_scores(scores, distance, 0.5)


def test_prune_scores_still_prunes_with_a_real_solve():
    scores, distance = scores_and_distance()
    pruned, result = ops.prune_scores(scores, distance, 0.5)
    assert result.status == OPTIMAL and pruned.any()


def test_the_prune_stage_names_the_video_in_a_failed_solve(monkeypatch):
    def failing(*args, **kwargs):
        raise RuntimeError('pruning: the pruning ILP ended with status 9 (TIME_LIMIT) and 0 solutions')
    monkeypatch.setattr(stages.ops, 'prune_scores', failing)
    scores, distance = scores_and_distance()
    c = SimpleNamespace(decoded=SimpleNamespace(video='/videos/va29.mp4'), scores=scores)
    with pytest.raises(RuntimeError, match=r'^/videos/va29.mp4: pruning: the pruning ILP ended with status 9'):
        stages.prune({'distance': distance, 'relevance_threshold': 0.5}, c)


def test_a_solve_without_a_solution_fails_the_pipeline_naming_the_video():
    from execution.pipeline import PipelineError, Stage, run
    from tests.execution import fake_stages as fs
    # Before the fix this video would have come out of the pipeline with no tracks; now the run stops.
    stages_ = [Stage('prune', fs.worker_setup, fs.prune_without_solution, 1)]
    with pytest.raises(PipelineError, match=r'(?s)prune\[0\] failed on .*va29.mp4.*TIME_LIMIT'):
        list(run(stages_, ['/videos/va29.mp4'], queue_maxsize=2))
