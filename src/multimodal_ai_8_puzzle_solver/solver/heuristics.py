"""Admissible heuristics for the 8-Puzzle with precomputed lookup tables."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from .state import GOAL_STATE

# Precompute goal row/col for each tile value 0..8
_GOAL_POS: dict[int, tuple[int, int]] = {
    tile: (idx // 3, idx % 3) for idx, tile in enumerate(GOAL_STATE)
}

# Precompute Manhattan distance lookup: _MD_TABLE[tile][idx]
_MD_TABLE: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        0 if tile == 0 else abs((idx // 3) - _GOAL_POS[tile][0]) + abs((idx % 3) - _GOAL_POS[tile][1])
        for idx in range(9)
    )
    for tile in range(9)
)


def misplaced_tiles(board: Sequence[int]) -> int:
    """Count numbered tiles (1..8) not currently in their goal cell."""
    return sum(1 for idx, tile in enumerate(board) if tile != 0 and tile != GOAL_STATE[idx])


def manhattan_distance(board: Sequence[int]) -> int:
    """Sum of L1 distances from each numbered tile to its goal position."""
    total = 0
    for idx, tile in enumerate(board):
        total += _MD_TABLE[tile][idx]
    return total


def linear_conflict_count(board: Sequence[int]) -> int:
    """Count row and column linear conflicts.

    Two tiles conflict when both are in their goal row (or column) and their
    relative order is reversed relative to the goal state. Each conflict adds
    at least 2 moves to the Manhattan distance bound.
    """
    conflicts = 0
    # Row conflicts
    for r in range(3):
        row_goal_cols: list[int] = []
        base = r * 3
        for c in range(3):
            tile = board[base + c]
            if tile != 0 and _GOAL_POS[tile][0] == r:
                row_goal_cols.append(_GOAL_POS[tile][1])
        for i in range(len(row_goal_cols)):
            for j in range(i + 1, len(row_goal_cols)):
                if row_goal_cols[i] > row_goal_cols[j]:
                    conflicts += 1

    # Column conflicts
    for c in range(3):
        col_goal_rows: list[int] = []
        for r in range(3):
            tile = board[r * 3 + c]
            if tile != 0 and _GOAL_POS[tile][1] == c:
                col_goal_rows.append(_GOAL_POS[tile][0])
        for i in range(len(col_goal_rows)):
            for j in range(i + 1, len(col_goal_rows)):
                if col_goal_rows[i] > col_goal_rows[j]:
                    conflicts += 1

    return conflicts


def manhattan_linear_conflict(board: Sequence[int]) -> int:
    """Admissible and consistent Manhattan Distance + 2 * Linear Conflicts."""
    return manhattan_distance(board) + 2 * linear_conflict_count(board)


def per_tile_manhattan(board: Sequence[int]) -> list[int]:
    """Return Manhattan displacement for each cell position 0..8 (0 for blank)."""
    return [_MD_TABLE[tile][idx] for idx, tile in enumerate(board)]


HEURISTICS: dict[str, Callable[[Sequence[int]], int]] = {
    "misplaced": misplaced_tiles,
    "manhattan": manhattan_distance,
    "manhattan_linear": manhattan_linear_conflict,
}
