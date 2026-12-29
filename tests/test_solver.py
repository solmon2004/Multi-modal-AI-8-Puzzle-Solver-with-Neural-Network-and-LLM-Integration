"""Tests for the deterministic 8-Puzzle solver, heuristics, and generator."""

from __future__ import annotations

import pytest

from multimodal_ai_8_puzzle_solver.solver import (
    GOAL_STATE,
    HARDEST_31_MOVES,
    SPIRAL_GOAL_STATE,
    apply_move,
    compare_algorithms,
    count_inversions,
    effective_branching_factor,
    generate_puzzle,
    generate_unsolvable_puzzle,
    is_solvable,
    is_valid_permutation,
    linear_conflict_count,
    manhattan_distance,
    manhattan_linear_conflict,
    misplaced_tiles,
    solve_astar,
    solve_bfs,
    solve_idastar,
)


def test_goal_state_and_validation() -> None:
    assert is_valid_permutation(GOAL_STATE)
    assert is_solvable(GOAL_STATE)
    assert count_inversions(GOAL_STATE) == 0
    assert misplaced_tiles(GOAL_STATE) == 0
    assert manhattan_distance(GOAL_STATE) == 0
    assert linear_conflict_count(GOAL_STATE) == 0
    assert not is_valid_permutation((1, 1, 2, 3, 4, 5, 6, 7, 8))


def test_unsolvable_parity_rejected() -> None:
    unsolv = (1, 2, 3, 4, 5, 6, 8, 7, 0)
    assert is_valid_permutation(unsolv)
    assert count_inversions(unsolv) == 1
    assert not is_solvable(unsolv)
    res = solve_astar(unsolv)
    assert not res.solved
    assert not res.solvable
    assert res.status == "unsolvable"


def test_random_solvable_optimal_cross_check() -> None:
    for seed in range(8):
        board = generate_puzzle(target_depth=9, seed=seed, exact=False)
        bfs_res = solve_bfs(board)
        ast_m = solve_astar(board, heuristic="manhattan")
        ast_lc = solve_astar(board, heuristic="manhattan_linear")
        ida_res = solve_idastar(board, heuristic="manhattan_linear")

        assert bfs_res.solved and ast_m.solved and ast_lc.solved and ida_res.solved
        assert ast_m.solution_length == bfs_res.solution_length
        assert ast_lc.solution_length == bfs_res.solution_length
        assert ida_res.solution_length == bfs_res.solution_length
        assert ast_lc.nodes_expanded <= bfs_res.nodes_expanded

        # Replay moves to verify every move is legal and lands on GOAL_STATE.
        cur = board
        for mv in ast_lc.moves:
            cur = apply_move(cur, mv)
        assert cur == GOAL_STATE


def test_linear_conflict_dominates_manhattan() -> None:
    # Row 0 has (2, 1, 3) -> tiles 2 and 1 conflict in goal row 0.
    board = (2, 1, 3, 4, 5, 6, 7, 8, 0)
    assert linear_conflict_count(board) == 1
    assert manhattan_linear_conflict(board) == manhattan_distance(board) + 2


def test_hardest_31_moves_state() -> None:
    assert is_solvable(HARDEST_31_MOVES)
    res = solve_idastar(HARDEST_31_MOVES, heuristic="manhattan_linear", max_nodes=500_000)
    assert res.solved
    assert res.solution_length == 31


def test_generator_and_comparison() -> None:
    u = generate_unsolvable_puzzle(seed=7)
    assert not is_solvable(u)
    p = generate_puzzle(target_depth=8, seed=11, exact=True)
    rows = compare_algorithms(p)
    assert len(rows) == 5
    assert all(r["solved"] for r in rows)
    assert len({r["solution_length"] for r in rows}) == 1
    assert effective_branching_factor(100, 5) > 1.0


@pytest.mark.parametrize("bad_depth", [-1, 32])
def test_generator_bounds(bad_depth: int) -> None:
    with pytest.raises(ValueError):
        generate_puzzle(bad_depth)


def test_spiral_goal_solves_classic_textbook_board() -> None:
    classic = (2, 8, 3, 1, 6, 4, 7, 0, 5)
    assert not is_solvable(classic, GOAL_STATE)
    assert is_solvable(classic, SPIRAL_GOAL_STATE)

    bfs_r = solve_bfs(classic, goal=SPIRAL_GOAL_STATE)
    ast_r = solve_astar(classic, heuristic="manhattan_linear", goal=SPIRAL_GOAL_STATE)
    ida_r = solve_idastar(classic, heuristic="manhattan_linear", goal=SPIRAL_GOAL_STATE)
    assert bfs_r.solved and ast_r.solved and ida_r.solved
    assert bfs_r.solution_length == ast_r.solution_length == ida_r.solution_length == 5
    cur = classic
    for mv in ast_r.moves:
        cur = apply_move(cur, mv)
    assert cur == SPIRAL_GOAL_STATE
    assert ast_r.goal_board == list(SPIRAL_GOAL_STATE)
