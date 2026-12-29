"""4x4 15-Puzzle optimal solver using IDA* with Manhattan + Linear Conflict."""

from __future__ import annotations

import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

Board15 = tuple[int, ...]

GOAL_15: Board15 = tuple(list(range(1, 16)) + [0])

_GOAL15_POS: dict[int, tuple[int, int]] = {
    tile: (idx // 4, idx % 4) for idx, tile in enumerate(GOAL_15)
}
_MD15_TABLE: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        0 if tile == 0 else abs((idx // 4) - _GOAL15_POS[tile][0]) + abs((idx % 4) - _GOAL15_POS[tile][1])
        for idx in range(16)
    )
    for tile in range(16)
)
_MOVE15_NAMES = {"U": "up", "D": "down", "L": "left", "R": "right"}
_OPPOSITE15 = {"U": "D", "D": "U", "L": "R", "R": "L"}
_NEIGHBORS15: tuple[tuple[tuple[int, str], ...], ...] = tuple(
    tuple(
        entry
        for dr, dc, d in ((1, 0, "U"), (-1, 0, "D"), (0, 1, "L"), (0, -1, "R"))
        if 0 <= (idx // 4 + dr) < 4 and 0 <= (idx % 4 + dc) < 4
        for entry in [((idx // 4 + dr) * 4 + (idx % 4 + dc), d)]
    )
    for idx in range(16)
)


def is_valid_15(board: Sequence[int]) -> bool:
    return len(board) == 16 and set(board) == set(range(16))


def count_inversions_15(board: Sequence[int]) -> int:
    tiles = [x for x in board if x != 0]
    inv = 0
    for i in range(len(tiles)):
        ti = tiles[i]
        for j in range(i + 1, len(tiles)):
            if ti > tiles[j]:
                inv += 1
    return inv


def blank_row_from_bottom(board: Sequence[int]) -> int:
    """1-indexed row of blank tile counted from the bottom row (1..4)."""
    return 4 - (list(board).index(0) // 4)


def is_solvable_15(board: Sequence[int]) -> bool:
    """For even-width 4x4 sliding puzzles, (inversions + blank_row_from_bottom) is invariant odd."""
    if not is_valid_15(board):
        return False
    return (count_inversions_15(board) + blank_row_from_bottom(board)) % 2 == 1


def manhattan_linear_15(board: Sequence[int]) -> int:
    """Admissible Manhattan distance + 2 * linear conflicts for 4x4 boards."""
    total = 0
    for idx, tile in enumerate(board):
        total += _MD15_TABLE[tile][idx]

    conflicts = 0
    for r in range(4):
        base = r * 4
        cols: list[int] = []
        for c in range(4):
            t = board[base + c]
            if t != 0 and _GOAL15_POS[t][0] == r:
                cols.append(_GOAL15_POS[t][1])
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                if cols[i] > cols[j]:
                    conflicts += 1

    for c in range(4):
        rows: list[int] = []
        for r in range(4):
            t = board[r * 4 + c]
            if t != 0 and _GOAL15_POS[t][1] == c:
                rows.append(_GOAL15_POS[t][0])
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                if rows[i] > rows[j]:
                    conflicts += 1

    return total + 2 * conflicts


def generate_puzzle_15(scramble_steps: int = 16, seed: int | None = None) -> list[int]:
    """Generate a guaranteed solvable 4x4 puzzle via non-backtracking random walk."""
    rng = random.Random(seed)
    state = list(GOAL_15)
    prev_move: str | None = None
    for _ in range(max(1, min(60, scramble_steps))):
        blank_idx = state.index(0)
        opts = [
            item for item in _NEIGHBORS15[blank_idx]
            if prev_move is None or item[1] != _OPPOSITE15[prev_move]
        ]
        tile_idx, move_dir = rng.choice(opts)
        state[blank_idx], state[tile_idx] = state[tile_idx], 0
        prev_move = move_dir
    return state


@dataclass
class Solve15Step:
    index: int
    board: list[int]
    move: str | None
    moved_tile: int | None
    description: str
    g: int
    h: int
    f: int


@dataclass
class Solve15Result:
    solved: bool
    solvable: bool
    status: str
    start_board: list[int]
    goal_board: list[int] = field(default_factory=lambda: list(GOAL_15))
    solution_length: int = 0
    moves: list[str] = field(default_factory=list)
    moved_tiles: list[int] = field(default_factory=list)
    steps: list[Solve15Step] = field(default_factory=list)
    nodes_expanded: int = 0
    runtime_ms: float = 0.0
    inversions: int = 0
    blank_row_from_bottom: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "runtime_ms": round(self.runtime_ms, 3),
        }


def solve_puzzle_15(board: Sequence[int], max_nodes: int = 800_000, max_time_s: float = 4.0) -> Solve15Result:
    """Solve a 4x4 15-puzzle optimally with IDA* (Manhattan + Linear Conflict)."""
    state = tuple(int(x) for x in board)
    if not is_valid_15(state):
        return Solve15Result(
            solved=False, solvable=False, status="invalid_board",
            start_board=list(state), error="Board must contain each integer 0..15 exactly once.",
        )
    inv = count_inversions_15(state)
    br = blank_row_from_bottom(state)
    if (inv + br) % 2 != 1:
        return Solve15Result(
            solved=False, solvable=False, status="unsolvable",
            start_board=list(state), inversions=inv, blank_row_from_bottom=br,
            error=f"Unsolvable 15-puzzle: inversions ({inv}) + blank row from bottom ({br}) = {inv + br} (even; requires odd).",
        )

    t0 = time.perf_counter()
    if state == GOAL_15:
        return Solve15Result(
            solved=True, solvable=True, status="solved", start_board=list(state),
            steps=[Solve15Step(0, list(state), None, None, "Already solved", 0, 0, 0)],
            inversions=inv, blank_row_from_bottom=br,
        )

    threshold = manhattan_linear_15(state)
    cur = list(state)
    blank_idx = cur.index(0)
    moves: list[str] = []
    moved_tiles: list[int] = []
    states_trace: list[list[int]] = [list(cur)]
    nodes_expanded = 0

    found = -1
    limit_hit = -2
    inf = 10**9

    def dfs(g: int, b_idx: int, prev_move: str | None, bound: int) -> int:
        nonlocal nodes_expanded
        h = manhattan_linear_15(cur)
        f = g + h
        if f > bound:
            return f
        if h == 0:
            return found
        nodes_expanded += 1
        if nodes_expanded > max_nodes or (nodes_expanded & 1023 == 0 and (time.perf_counter() - t0) > max_time_s):
            return limit_hit

        min_ex = inf
        for tile_idx, move_dir in _NEIGHBORS15[b_idx]:
            if prev_move is not None and move_dir == _OPPOSITE15[prev_move]:
                continue
            tile = cur[tile_idx]
            cur[b_idx], cur[tile_idx] = tile, 0
            moves.append(move_dir)
            moved_tiles.append(tile)
            states_trace.append(list(cur))

            t = dfs(g + 1, tile_idx, move_dir, bound)
            if t in (found, limit_hit):
                return t
            if t < min_ex:
                min_ex = t

            states_trace.pop()
            moved_tiles.pop()
            moves.pop()
            cur[b_idx], cur[tile_idx] = 0, tile
        return min_ex

    while True:
        out = dfs(0, blank_idx, None, threshold)
        if out == found:
            elapsed = (time.perf_counter() - t0) * 1000.0
            steps: list[Solve15Step] = []
            for idx, b in enumerate(states_trace):
                h_v = manhattan_linear_15(b)
                if idx == 0:
                    steps.append(Solve15Step(0, b, None, None, "Initial 4x4 state", 0, h_v, h_v))
                else:
                    mv = moves[idx - 1]
                    tl = moved_tiles[idx - 1]
                    steps.append(Solve15Step(idx, b, mv, tl, f"Slide tile {tl} {_MOVE15_NAMES[mv]}", idx, h_v, idx + h_v))
            return Solve15Result(
                solved=True, solvable=True, status="solved",
                start_board=list(state), solution_length=len(moves),
                moves=moves, moved_tiles=moved_tiles, steps=steps,
                nodes_expanded=nodes_expanded, runtime_ms=elapsed,
                inversions=inv, blank_row_from_bottom=br,
            )
        if out in (limit_hit, inf):
            status = "time_or_node_limit" if out == limit_hit else "exhausted"
            return Solve15Result(
                solved=False, solvable=True, status=status,
                start_board=list(state), nodes_expanded=nodes_expanded,
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
                inversions=inv, blank_row_from_bottom=br,
                error="IDA* reached node/time safety limit on this deep 4x4 scramble. Try an easier/medium scramble.",
            )
        threshold = out
