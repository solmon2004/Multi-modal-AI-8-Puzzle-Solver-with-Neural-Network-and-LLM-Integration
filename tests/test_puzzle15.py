"""Tests for the 4x4 15-Puzzle IDA* solver and parity invariants."""

from __future__ import annotations

from multimodal_ai_8_puzzle_solver.solver.puzzle15 import (
    GOAL_15,
    blank_row_from_bottom,
    generate_puzzle_15,
    is_solvable_15,
    solve_puzzle_15,
)


def test_15_puzzle_parity_and_goal() -> None:
    assert is_solvable_15(GOAL_15)
    assert blank_row_from_bottom(GOAL_15) == 1
    # Swapping 14 and 15 flips parity -> unsolvable.
    bad = list(range(1, 14)) + [15, 14, 0]
    assert not is_solvable_15(bad)
    res = solve_puzzle_15(bad)
    assert not res.solved and res.status == "unsolvable"


def test_15_puzzle_solves_scrambled_optimally() -> None:
    board = generate_puzzle_15(scramble_steps=14, seed=42)
    assert is_solvable_15(board)
    res = solve_puzzle_15(board)
    assert res.solved
    assert res.solution_length <= 14
    assert res.steps[-1].board == list(GOAL_15)
