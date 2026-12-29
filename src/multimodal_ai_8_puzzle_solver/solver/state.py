"""Immutable 8-Puzzle board state representation, validation, and transitions."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

BoardState = tuple[int, int, int, int, int, int, int, int, int]

GOAL_STATE: BoardState = (1, 2, 3, 4, 5, 6, 7, 8, 0)
SPIRAL_GOAL_STATE: BoardState = (1, 2, 3, 8, 0, 4, 7, 6, 5)
GOAL_PRESETS: dict[str, BoardState] = {
    "standard": GOAL_STATE,
    "spiral": SPIRAL_GOAL_STATE,
}
VALID_DIGITS: frozenset[int] = frozenset(range(9))

MOVE_NAMES: dict[str, str] = {
    "U": "up",
    "D": "down",
    "L": "left",
    "R": "right",
}

OPPOSITE_MOVE: dict[str, str] = {
    "U": "D",
    "D": "U",
    "L": "R",
    "R": "L",
}

# For each blank index 0..8, precompute tuples of (tile_index, tile_slide_direction).
# Direction indicates which way the *numbered tile* slides into the blank space.
_NEIGHBOR_TABLE: tuple[tuple[tuple[int, str], ...], ...] = tuple(
    tuple(
        entry
        for dr, dc, direction in (
            (1, 0, "U"),   # tile below slides up
            (-1, 0, "D"),  # tile above slides down
            (0, 1, "L"),   # tile right slides left
            (0, -1, "R"),  # tile left slides right
        )
        if 0 <= (idx // 3 + dr) < 3 and 0 <= (idx % 3 + dc) < 3
        for entry in [((idx // 3 + dr) * 3 + (idx % 3 + dc), direction)]
    )
    for idx in range(9)
)


def parse_board(board: Sequence[int] | Sequence[Sequence[int]]) -> BoardState:
    """Convert a flat 9-element sequence or 3x3 nested sequence into a BoardState."""
    flat: list[int] = []
    for item in board:
        if isinstance(item, Iterable) and not isinstance(item, (str, bytes)):
            flat.extend(int(x) for x in item)
        else:
            flat.append(int(item))
    if len(flat) != 9:
        raise ValueError(f"Expected 9 cells for an 8-puzzle board, got {len(flat)}")
    return (
        flat[0], flat[1], flat[2],
        flat[3], flat[4], flat[5],
        flat[6], flat[7], flat[8],
    )


def board_to_matrix(board: Sequence[int]) -> list[list[int]]:
    """Return a 3x3 nested list representation of a flat board."""
    if len(board) != 9:
        raise ValueError(f"Expected 9 cells, got {len(board)}")
    return [list(board[0:3]), list(board[3:6]), list(board[6:9])]


def matrix_to_board(matrix: Sequence[Sequence[int]]) -> BoardState:
    """Flatten a 3x3 matrix into a BoardState."""
    return parse_board(matrix)


def is_valid_permutation(board: Sequence[int]) -> bool:
    """True iff the board contains each integer 0..8 exactly once."""
    return len(board) == 9 and set(board) == VALID_DIGITS


def count_inversions(board: Sequence[int]) -> int:
    """Count pairwise inversions ignoring the blank tile (0)."""
    tiles = [x for x in board if x != 0]
    inversions = 0
    for i in range(len(tiles)):
        ti = tiles[i]
        for j in range(i + 1, len(tiles)):
            if ti > tiles[j]:
                inversions += 1
    return inversions


def is_solvable(board: Sequence[int], goal: Sequence[int] = GOAL_STATE) -> bool:
    """Check whether `board` can reach `goal` under legal tile slides.

    For any odd-width sliding puzzle (3x3), legal moves preserve inversion parity.
    """
    if not is_valid_permutation(board) or not is_valid_permutation(goal):
        return False
    return (count_inversions(board) % 2) == (count_inversions(goal) % 2)


def neighbors(board: BoardState) -> list[tuple[BoardState, str, int]]:
    """Return legal successor states as `(next_board, move_dir, moved_tile)`."""
    blank_idx = board.index(0)
    result: list[tuple[BoardState, str, int]] = []
    for tile_idx, move_dir in _NEIGHBOR_TABLE[blank_idx]:
        tile = board[tile_idx]
        nxt = list(board)
        nxt[blank_idx] = tile
        nxt[tile_idx] = 0
        result.append((tuple(nxt), move_dir, tile))  # type: ignore[arg-type]
    return result


def apply_move(board: BoardState, move_dir: str) -> BoardState:
    """Apply a single tile-slide direction ('U', 'D', 'L', 'R') to `board`."""
    direction = move_dir.upper()
    if direction not in MOVE_NAMES:
        raise ValueError(f"Invalid move direction: {move_dir!r}")
    for nxt, d, _ in neighbors(board):
        if d == direction:
            return nxt
    raise ValueError(f"Move {direction!r} is illegal from board {board}")


def apply_tile_slide(board: BoardState, tile: int) -> tuple[BoardState, str]:
    """Slide numbered tile `tile` into the adjacent blank space if legal."""
    for nxt, d, moved in neighbors(board):
        if moved == tile:
            return nxt, d
    raise ValueError(f"Tile {tile} is not adjacent to the blank space")


def board_to_str(board: Sequence[int]) -> str:
    """Format a board as a readable 3-line ASCII grid."""
    rows = []
    for r in range(3):
        cells = ["_" if v == 0 else str(v) for v in board[r * 3 : (r + 1) * 3]]
        rows.append(" ".join(cells))
    return "\n".join(rows)
