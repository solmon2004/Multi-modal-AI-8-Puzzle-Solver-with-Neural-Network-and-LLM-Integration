"""Difficulty-controlled 8-Puzzle generator with exact distance checks."""

from __future__ import annotations

import random

from .search import solve_astar
from .state import GOAL_STATE, OPPOSITE_MOVE, BoardState, is_solvable, neighbors

# Known optimal 31-move 8-Puzzle antipodes relative to (1,2,3,4,5,6,7,8,0).
HARDEST_31_MOVES: BoardState = (8, 6, 7, 2, 5, 4, 3, 0, 1)
HARDEST_31_STATES: tuple[BoardState, ...] = (
    (8, 6, 7, 2, 5, 4, 3, 0, 1),
    (6, 4, 7, 8, 5, 0, 3, 2, 1),
)


def _random_walk(steps: int, rng: random.Random) -> BoardState:
    current = GOAL_STATE
    prev_move: str | None = None
    for _ in range(steps):
        options = [
            item
            for item in neighbors(current)
            if prev_move is None or item[1] != OPPOSITE_MOVE[prev_move]
        ]
        nxt, move_dir, _ = rng.choice(options)
        current = nxt
        prev_move = move_dir
    return current


def generate_puzzle(
    target_depth: int = 12,
    seed: int | None = None,
    exact: bool = False,
    max_attempts: int = 80,
) -> BoardState:
    """Generate a solvable 8-puzzle near (or exactly at) `target_depth` optimal moves."""
    if target_depth < 0 or target_depth > 31:
        raise ValueError("8-puzzle optimal depth must be between 0 and 31.")
    if target_depth == 0:
        return GOAL_STATE
    if target_depth == 31:
        rng = random.Random(seed)
        return rng.choice(HARDEST_31_STATES)

    rng = random.Random(seed)
    if not exact:
        # Random walk of target_depth with no immediate backtrack.
        candidate = _random_walk(target_depth, rng)
        if candidate == GOAL_STATE:
            candidate = _random_walk(target_depth + 2, rng)
        return candidate

    best_board = GOAL_STATE
    best_gap = 100
    for _ in range(max_attempts):
        # Slightly oversample walk length since optimal depth <= walk length.
        walk_len = min(45, target_depth + rng.randint(0, max(2, target_depth // 2)))
        candidate = _random_walk(walk_len, rng)
        res = solve_astar(candidate, heuristic="manhattan_linear", max_nodes=200_000)
        if not res.solved:
            continue
        if res.solution_length == target_depth:
            return candidate
        gap = abs(res.solution_length - target_depth)
        if gap < best_gap:
            best_gap = gap
            best_board = candidate
    return best_board


def generate_unsolvable_puzzle(seed: int | None = None) -> BoardState:
    """Generate a plausible odd-parity (unsolvable) 8-puzzle configuration."""
    base = list(generate_puzzle(target_depth=14, seed=seed, exact=False))
    # Swap the first two non-blank tiles to flip inversion parity by 1.
    non_blank = [idx for idx, val in enumerate(base) if val != 0]
    i, j = non_blank[0], non_blank[1]
    base[i], base[j] = base[j], base[i]
    state: BoardState = tuple(base)  # type: ignore[assignment]
    assert not is_solvable(state)
    return state


def generate_puzzle_suite(
    depths: tuple[int, ...] = (4, 8, 12, 16, 20, 24),
    per_depth: int = 5,
    seed: int = 42,
) -> list[dict[str, object]]:
    """Create a reproducible suite of puzzles tagged with exact optimal depths."""
    rng = random.Random(seed)
    suite: list[dict[str, object]] = []
    for depth in depths:
        seen: set[BoardState] = set()
        for idx in range(per_depth):
            for _ in range(10):
                sub_seed = rng.randint(0, 10_000_000)
                board = generate_puzzle(depth, seed=sub_seed, exact=True, max_attempts=60)
                if board not in seen:
                    seen.add(board)
                    break
            res = solve_astar(board, heuristic="manhattan_linear")
            suite.append(
                {
                    "id": f"d{depth}_{idx}",
                    "target_depth": depth,
                    "optimal_depth": res.solution_length,
                    "board": list(board),
                }
            )
    return suite
