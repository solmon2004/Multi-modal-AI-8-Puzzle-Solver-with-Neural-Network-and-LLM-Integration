"""BFS, A*, and IDA* optimal solvers with rich per-step telemetry."""

from __future__ import annotations

import heapq
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from .heuristics import HEURISTICS, linear_conflict_count, manhattan_distance, per_tile_manhattan
from .state import (
    GOAL_STATE,
    MOVE_NAMES,
    OPPOSITE_MOVE,
    BoardState,
    count_inversions,
    is_solvable,
    is_valid_permutation,
    neighbors,
    parse_board,
)


@dataclass
class SolveStep:
    index: int
    board: list[int]
    move: str | None
    moved_tile: int | None
    description: str
    g: int
    h: int
    f: int
    manhattan: int
    linear_conflicts: int
    tile_distances: list[int]


@dataclass
class SolveResult:
    solved: bool
    solvable: bool
    algorithm: str
    heuristic: str
    status: str
    start_board: list[int]
    goal_board: list[int] = field(default_factory=lambda: list(GOAL_STATE))
    solution_length: int = 0
    moves: list[str] = field(default_factory=list)
    moved_tiles: list[int] = field(default_factory=list)
    steps: list[SolveStep] = field(default_factory=list)
    nodes_expanded: int = 0
    nodes_generated: int = 0
    peak_frontier: int = 0
    runtime_ms: float = 0.0
    effective_branching_factor: float = 0.0
    inversions: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "solved": self.solved,
            "solvable": self.solvable,
            "algorithm": self.algorithm,
            "heuristic": self.heuristic,
            "status": self.status,
            "start_board": self.start_board,
            "goal_board": self.goal_board,
            "solution_length": self.solution_length,
            "moves": self.moves,
            "moved_tiles": self.moved_tiles,
            "steps": [asdict(step) for step in self.steps],
            "nodes_expanded": self.nodes_expanded,
            "nodes_generated": self.nodes_generated,
            "peak_frontier": self.peak_frontier,
            "runtime_ms": round(self.runtime_ms, 3),
            "effective_branching_factor": round(self.effective_branching_factor, 4),
            "inversions": self.inversions,
            "error": self.error,
        }


def effective_branching_factor(nodes_generated: int, depth: int) -> float:
    """Solve N = 1 + b + b^2 + ... + b^d via bisection."""
    if depth <= 0 or nodes_generated <= 1:
        return 0.0
    if nodes_generated <= depth + 1:
        return 1.0

    low, high = 1.0, float(max(2, nodes_generated))
    for _ in range(50):
        mid = (low + high) / 2.0
        # Geometric sum without overflow
        total = 1.0
        power = 1.0
        for _ in range(depth):
            power *= mid
            total += power
            if total > nodes_generated:
                break
        if total < nodes_generated:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def _build_steps(
    start: BoardState,
    path_states: list[BoardState],
    moves: list[str],
    moved_tiles: list[int],
    heuristic_name: str,
    goal: BoardState = GOAL_STATE,
) -> list[SolveStep]:
    h_fn = HEURISTICS.get(heuristic_name, HEURISTICS["manhattan_linear"])
    steps: list[SolveStep] = []
    for idx, state in enumerate(path_states):
        g = idx
        h = h_fn(state, goal)
        md = manhattan_distance(state, goal)
        lc = linear_conflict_count(state, goal)
        if idx == 0:
            move_dir = None
            tile = None
            desc = "Initial board state"
        else:
            move_dir = moves[idx - 1]
            tile = moved_tiles[idx - 1]
            desc = f"Slide tile {tile} {MOVE_NAMES[move_dir]}"
        steps.append(
            SolveStep(
                index=idx,
                board=list(state),
                move=move_dir,
                moved_tile=tile,
                description=desc,
                g=g,
                h=h,
                f=g + h,
                manhattan=md,
                linear_conflicts=lc,
                tile_distances=per_tile_manhattan(state, goal),
            )
        )
    return steps


def _precheck(
    board: Sequence[int],
    algorithm: str,
    heuristic: str,
    goal: Sequence[int] = GOAL_STATE,
) -> tuple[BoardState | None, BoardState, SolveResult | None]:
    goal_state = parse_board(goal)
    if not is_valid_permutation(goal_state):
        return None, goal_state, SolveResult(
            solved=False,
            solvable=False,
            algorithm=algorithm,
            heuristic=heuristic,
            status="invalid_goal",
            start_board=list(board),
            goal_board=list(goal_state),
            error="Goal board must contain each digit 0..8 exactly once.",
        )
    try:
        state = parse_board(board)
    except ValueError as exc:
        return None, goal_state, SolveResult(
            solved=False,
            solvable=False,
            algorithm=algorithm,
            heuristic=heuristic,
            status="invalid_board",
            start_board=list(board),
            goal_board=list(goal_state),
            error=str(exc),
        )

    if not is_valid_permutation(state):
        return None, goal_state, SolveResult(
            solved=False,
            solvable=False,
            algorithm=algorithm,
            heuristic=heuristic,
            status="invalid_permutation",
            start_board=list(state),
            goal_board=list(goal_state),
            error="Board must contain each digit 0..8 exactly once.",
        )

    inv = count_inversions(state)
    goal_parity = "even" if count_inversions(goal_state) % 2 == 0 else "odd"
    if not is_solvable(state, goal_state):
        return None, goal_state, SolveResult(
            solved=False,
            solvable=False,
            algorithm=algorithm,
            heuristic=heuristic,
            status="unsolvable",
            start_board=list(state),
            goal_board=list(goal_state),
            inversions=inv,
            error=(
                f"Unsolvable for selected goal: inversion count is {inv} "
                f"({'even' if inv % 2 == 0 else 'odd'} parity; target goal requires {goal_parity} parity)."
            ),
        )
    return state, goal_state, None


def solve_bfs(
    board: Sequence[int],
    max_nodes: int = 200_000,
    goal: Sequence[int] = GOAL_STATE,
) -> SolveResult:
    """Solve with Breadth-First Search (guaranteed optimal unweighted baseline)."""
    start, goal_state, early = _precheck(board, algorithm="bfs", heuristic="none", goal=goal)
    if early is not None or start is None:
        return early  # type: ignore[return-value]

    t0 = time.perf_counter()
    inv = count_inversions(start)
    if start == goal_state:
        steps = _build_steps(start, [start], [], [], "manhattan_linear", goal_state)
        return SolveResult(
            solved=True,
            solvable=True,
            algorithm="bfs",
            heuristic="none",
            status="solved",
            start_board=list(start),
            goal_board=list(goal_state),
            steps=steps,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            inversions=inv,
        )

    queue: deque[BoardState] = deque([start])
    parent: dict[BoardState, tuple[BoardState | None, str, int]] = {start: (None, "", 0)}
    nodes_expanded = 0
    nodes_generated = 1
    peak_frontier = 1

    while queue:
        current = queue.popleft()
        nodes_expanded += 1
        if nodes_expanded > max_nodes:
            return SolveResult(
                solved=False,
                solvable=True,
                algorithm="bfs",
                heuristic="none",
                status="node_limit_exceeded",
                start_board=list(start),
                goal_board=list(goal_state),
                nodes_expanded=nodes_expanded - 1,
                nodes_generated=nodes_generated,
                peak_frontier=peak_frontier,
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
                inversions=inv,
                error=f"Exceeded BFS expansion limit ({max_nodes:,} nodes).",
            )

        for nxt, move_dir, tile in neighbors(current):
            if nxt in parent:
                continue
            parent[nxt] = (current, move_dir, tile)
            nodes_generated += 1
            if nxt == goal_state:
                path_states, moves, moved_tiles = _reconstruct(parent, nxt)
                elapsed = (time.perf_counter() - t0) * 1000.0
                steps = _build_steps(start, path_states, moves, moved_tiles, "manhattan_linear", goal_state)
                return SolveResult(
                    solved=True,
                    solvable=True,
                    algorithm="bfs",
                    heuristic="none",
                    status="solved",
                    start_board=list(start),
                    goal_board=list(goal_state),
                    solution_length=len(moves),
                    moves=moves,
                    moved_tiles=moved_tiles,
                    steps=steps,
                    nodes_expanded=nodes_expanded,
                    nodes_generated=nodes_generated,
                    peak_frontier=max(peak_frontier, len(queue)),
                    runtime_ms=elapsed,
                    effective_branching_factor=effective_branching_factor(
                        nodes_generated, len(moves)
                    ),
                    inversions=inv,
                )
            queue.append(nxt)
        if len(queue) > peak_frontier:
            peak_frontier = len(queue)

    return SolveResult(
        solved=False,
        solvable=False,
        algorithm="bfs",
        heuristic="none",
        status="exhausted",
        start_board=list(start),
        goal_board=list(goal_state),
        nodes_expanded=nodes_expanded,
        nodes_generated=nodes_generated,
        peak_frontier=peak_frontier,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        inversions=inv,
    )


def solve_astar(
    board: Sequence[int],
    heuristic: str = "manhattan_linear",
    max_nodes: int = 400_000,
    goal: Sequence[int] = GOAL_STATE,
) -> SolveResult:
    """Solve with A* using an admissible heuristic."""
    if heuristic not in HEURISTICS:
        raise ValueError(f"Unknown heuristic {heuristic!r}; choose from {sorted(HEURISTICS)}")

    start, goal_state, early = _precheck(board, algorithm="astar", heuristic=heuristic, goal=goal)
    if early is not None or start is None:
        return early  # type: ignore[return-value]

    h_fn = HEURISTICS[heuristic]
    t0 = time.perf_counter()
    inv = count_inversions(start)
    if start == goal_state:
        steps = _build_steps(start, [start], [], [], heuristic, goal_state)
        return SolveResult(
            solved=True,
            solvable=True,
            algorithm="astar",
            heuristic=heuristic,
            status="solved",
            start_board=list(start),
            goal_board=list(goal_state),
            steps=steps,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            inversions=inv,
        )

    counter = 0
    h0 = h_fn(start, goal_state)
    # Priority tuple: (f, h, tie_breaker, state) — prefer lower h on equal f.
    heap: list[tuple[int, int, int, BoardState]] = [(h0, h0, counter, start)]
    best_g: dict[BoardState, int] = {start: 0}
    parent: dict[BoardState, tuple[BoardState | None, str, int]] = {start: (None, "", 0)}
    nodes_expanded = 0
    nodes_generated = 1
    peak_frontier = 1

    while heap:
        _, _, _, current = heapq.heappop(heap)
        curr_g = best_g[current]
        if current == goal_state:
            path_states, moves, moved_tiles = _reconstruct(parent, current)
            elapsed = (time.perf_counter() - t0) * 1000.0
            steps = _build_steps(start, path_states, moves, moved_tiles, heuristic, goal_state)
            return SolveResult(
                solved=True,
                solvable=True,
                algorithm="astar",
                heuristic=heuristic,
                status="solved",
                start_board=list(start),
                goal_board=list(goal_state),
                solution_length=len(moves),
                moves=moves,
                moved_tiles=moved_tiles,
                steps=steps,
                nodes_expanded=nodes_expanded,
                nodes_generated=nodes_generated,
                peak_frontier=peak_frontier,
                runtime_ms=elapsed,
                effective_branching_factor=effective_branching_factor(
                    nodes_generated, len(moves)
                ),
                inversions=inv,
            )

        nodes_expanded += 1
        if nodes_expanded > max_nodes:
            return SolveResult(
                solved=False,
                solvable=True,
                algorithm="astar",
                heuristic=heuristic,
                status="node_limit_exceeded",
                start_board=list(start),
                goal_board=list(goal_state),
                nodes_expanded=nodes_expanded - 1,
                nodes_generated=nodes_generated,
                peak_frontier=peak_frontier,
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
                inversions=inv,
                error=f"Exceeded A* expansion limit ({max_nodes:,} nodes).",
            )

        next_g = curr_g + 1
        for nxt, move_dir, tile in neighbors(current):
            prev_best = best_g.get(nxt)
            if prev_best is not None and next_g >= prev_best:
                continue
            best_g[nxt] = next_g
            parent[nxt] = (current, move_dir, tile)
            h_val = h_fn(nxt, goal_state)
            counter += 1
            heapq.heappush(heap, (next_g + h_val, h_val, counter, nxt))
            nodes_generated += 1
        if len(heap) > peak_frontier:
            peak_frontier = len(heap)

    return SolveResult(
        solved=False,
        solvable=False,
        algorithm="astar",
        heuristic=heuristic,
        status="exhausted",
        start_board=list(start),
        goal_board=list(goal_state),
        nodes_expanded=nodes_expanded,
        nodes_generated=nodes_generated,
        peak_frontier=peak_frontier,
        runtime_ms=(time.perf_counter() - t0) * 1000.0,
        inversions=inv,
    )


def solve_idastar(
    board: Sequence[int],
    heuristic: str = "manhattan_linear",
    max_nodes: int = 2_000_000,
    goal: Sequence[int] = GOAL_STATE,
) -> SolveResult:
    """Solve with Iterative Deepening A* (optimal, O(depth) memory)."""
    if heuristic not in HEURISTICS:
        raise ValueError(f"Unknown heuristic {heuristic!r}; choose from {sorted(HEURISTICS)}")

    start, goal_state, early = _precheck(board, algorithm="idastar", heuristic=heuristic, goal=goal)
    if early is not None or start is None:
        return early  # type: ignore[return-value]

    h_fn = HEURISTICS[heuristic]
    t0 = time.perf_counter()
    inv = count_inversions(start)
    if start == goal_state:
        steps = _build_steps(start, [start], [], [], heuristic, goal_state)
        return SolveResult(
            solved=True,
            solvable=True,
            algorithm="idastar",
            heuristic=heuristic,
            status="solved",
            start_board=list(start),
            goal_board=list(goal_state),
            steps=steps,
            runtime_ms=(time.perf_counter() - t0) * 1000.0,
            inversions=inv,
        )

    threshold = h_fn(start, goal_state)
    path_states: list[BoardState] = [start]
    path_set: set[BoardState] = {start}
    moves: list[str] = []
    moved_tiles: list[int] = []
    nodes_expanded = 0
    nodes_generated = 1
    peak_depth = 1

    # Sentinel values
    found = -1
    limit_hit = -2
    inf = 10**9

    def dfs(g: int, prev_move: str | None, bound: int) -> int:
        nonlocal nodes_expanded, nodes_generated, peak_depth
        current = path_states[-1]
        f = g + h_fn(current, goal_state)
        if f > bound:
            return f
        if current == goal_state:
            return found

        nodes_expanded += 1
        if nodes_expanded > max_nodes:
            return limit_hit

        min_excess = inf
        for nxt, move_dir, tile in neighbors(current):
            if prev_move is not None and move_dir == OPPOSITE_MOVE[prev_move]:
                continue
            if nxt in path_set:
                continue
            nodes_generated += 1
            path_states.append(nxt)
            path_set.add(nxt)
            moves.append(move_dir)
            moved_tiles.append(tile)
            if len(path_states) > peak_depth:
                peak_depth = len(path_states)

            t = dfs(g + 1, move_dir, bound)
            if t in (found, limit_hit):
                return t
            if t < min_excess:
                min_excess = t

            path_states.pop()
            path_set.remove(nxt)
            moves.pop()
            moved_tiles.pop()
        return min_excess

    while True:
        outcome = dfs(0, None, threshold)
        if outcome == found:
            elapsed = (time.perf_counter() - t0) * 1000.0
            steps = _build_steps(start, path_states, moves, moved_tiles, heuristic, goal_state)
            return SolveResult(
                solved=True,
                solvable=True,
                algorithm="idastar",
                heuristic=heuristic,
                status="solved",
                start_board=list(start),
                goal_board=list(goal_state),
                solution_length=len(moves),
                moves=moves,
                moved_tiles=moved_tiles,
                steps=steps,
                nodes_expanded=nodes_expanded,
                nodes_generated=nodes_generated,
                peak_frontier=peak_depth,
                runtime_ms=elapsed,
                effective_branching_factor=effective_branching_factor(
                    nodes_generated, len(moves)
                ),
                inversions=inv,
            )
        if outcome in (limit_hit, inf):
            status = "node_limit_exceeded" if outcome == limit_hit else "exhausted"
            return SolveResult(
                solved=False,
                solvable=True,
                algorithm="idastar",
                heuristic=heuristic,
                status=status,
                start_board=list(start),
                goal_board=list(goal_state),
                nodes_expanded=nodes_expanded,
                nodes_generated=nodes_generated,
                peak_frontier=peak_depth,
                runtime_ms=(time.perf_counter() - t0) * 1000.0,
                inversions=inv,
                error=f"IDA* stopped with status: {status}.",
            )
        threshold = outcome


def _reconstruct(
    parent: dict[BoardState, tuple[BoardState | None, str, int]],
    goal: BoardState,
) -> tuple[list[BoardState], list[str], list[int]]:
    states: list[BoardState] = []
    moves: list[str] = []
    tiles: list[int] = []
    cur: BoardState | None = goal
    while cur is not None:
        states.append(cur)
        prev, move_dir, tile = parent[cur]
        if prev is not None:
            moves.append(move_dir)
            tiles.append(tile)
        cur = prev
    states.reverse()
    moves.reverse()
    tiles.reverse()
    return states, moves, tiles


def compare_algorithms(
    board: Sequence[int],
    max_bfs_nodes: int = 120_000,
    max_astar_nodes: int = 300_000,
    max_idastar_nodes: int = 1_500_000,
    goal: Sequence[int] = GOAL_STATE,
) -> list[dict[str, Any]]:
    """Run all five solver configurations and return compact comparison records."""
    runs = [
        ("BFS", "none", solve_bfs(board, max_nodes=max_bfs_nodes, goal=goal)),
        ("A*", "misplaced", solve_astar(board, heuristic="misplaced", max_nodes=max_astar_nodes, goal=goal)),
        ("A*", "manhattan", solve_astar(board, heuristic="manhattan", max_nodes=max_astar_nodes, goal=goal)),
        (
            "A*",
            "manhattan_linear",
            solve_astar(board, heuristic="manhattan_linear", max_nodes=max_astar_nodes, goal=goal),
        ),
        (
            "IDA*",
            "manhattan_linear",
            solve_idastar(board, heuristic="manhattan_linear", max_nodes=max_idastar_nodes, goal=goal),
        ),
    ]
    rows: list[dict[str, Any]] = []
    for label, heuristic, res in runs:
        rows.append(
            {
                "label": f"{label} ({heuristic})" if heuristic != "none" else label,
                "algorithm": res.algorithm,
                "heuristic": heuristic,
                "solved": res.solved,
                "status": res.status,
                "solution_length": res.solution_length if res.solved else None,
                "nodes_expanded": res.nodes_expanded,
                "nodes_generated": res.nodes_generated,
                "peak_frontier": res.peak_frontier,
                "runtime_ms": round(res.runtime_ms, 3),
                "effective_branching_factor": round(res.effective_branching_factor, 4),
            }
        )
    return rows
