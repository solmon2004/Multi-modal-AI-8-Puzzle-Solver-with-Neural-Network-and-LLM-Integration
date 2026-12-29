"""Admissible heuristics for the 8-Puzzle supporting arbitrary target goal states."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache

from .state import GOAL_STATE, BoardState


@lru_cache(maxsize=8)
def _goal_tables(goal: BoardState) -> tuple[dict[int, tuple[int, int]], tuple[tuple[int, ...], ...]]:
    goal_pos = {tile: (idx // 3, idx % 3) for idx, tile in enumerate(goal)}
    md_table = tuple(
        tuple(
            0 if tile == 0 else abs((idx // 3) - goal_pos[tile][0]) + abs((idx % 3) - goal_pos[tile][1])
            for idx in range(9)
        )
        for tile in range(9)
    )
    return goal_pos, md_table


def _as_goal_tuple(goal: Sequence[int]) -> BoardState:
    return (
        int(goal[0]), int(goal[1]), int(goal[2]),
        int(goal[3]), int(goal[4]), int(goal[5]),
        int(goal[6]), int(goal[7]), int(goal[8]),
    )


def misplaced_tiles(board: Sequence[int], goal: Sequence[int] = GOAL_STATE) -> int:
    """Count numbered tiles (1..8) not currently in their goal cell."""
    return sum(1 for idx, tile in enumerate(board) if tile != 0 and tile != goal[idx])


def manhattan_distance(board: Sequence[int], goal: Sequence[int] = GOAL_STATE) -> int:
    """Sum of L1 distances from each numbered tile to its goal position."""
    _, md_table = _goal_tables(_as_goal_tuple(goal))
    total = 0
    for idx, tile in enumerate(board):
        total += md_table[tile][idx]
    return total


def linear_conflict_count(board: Sequence[int], goal: Sequence[int] = GOAL_STATE) -> int:
    """Count row and column linear conflicts relative to `goal`.

    Two tiles conflict when both are in their goal row (or column) and their
    relative order is reversed relative to `goal`. Each conflict adds at least
    2 moves to the Manhattan distance bound.
    """
    goal_pos, _ = _goal_tables(_as_goal_tuple(goal))
    conflicts = 0
    # Row conflicts
    for r in range(3):
        row_goal_cols: list[int] = []
        base = r * 3
        for c in range(3):
            tile = board[base + c]
            if tile != 0 and goal_pos[tile][0] == r:
                row_goal_cols.append(goal_pos[tile][1])
        for i in range(len(row_goal_cols)):
            for j in range(i + 1, len(row_goal_cols)):
                if row_goal_cols[i] > row_goal_cols[j]:
                    conflicts += 1

    # Column conflicts
    for c in range(3):
        col_goal_rows: list[int] = []
        for r in range(3):
            tile = board[r * 3 + c]
            if tile != 0 and goal_pos[tile][1] == c:
                col_goal_rows.append(goal_pos[tile][0])
        for i in range(len(col_goal_rows)):
            for j in range(i + 1, len(col_goal_rows)):
                if col_goal_rows[i] > col_goal_rows[j]:
                    conflicts += 1

    return conflicts


def manhattan_linear_conflict(board: Sequence[int], goal: Sequence[int] = GOAL_STATE) -> int:
    """Admissible and consistent Manhattan Distance + 2 * Linear Conflicts."""
    return manhattan_distance(board, goal) + 2 * linear_conflict_count(board, goal)


def per_tile_manhattan(board: Sequence[int], goal: Sequence[int] = GOAL_STATE) -> list[int]:
    """Return Manhattan displacement for each cell position 0..8 (0 for blank)."""
    _, md_table = _goal_tables(_as_goal_tuple(goal))
    return [md_table[tile][idx] for idx, tile in enumerate(board)]


HEURISTICS: dict[str, Callable[[Sequence[int], Sequence[int]], int]] = {
    "misplaced": misplaced_tiles,
    "manhattan": manhattan_distance,
    "manhattan_linear": manhattan_linear_conflict,
}
