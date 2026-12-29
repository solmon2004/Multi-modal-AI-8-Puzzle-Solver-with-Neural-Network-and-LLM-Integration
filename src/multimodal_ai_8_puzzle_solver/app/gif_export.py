"""Render animated 8-Puzzle solution GIFs with step telemetry headers."""

from __future__ import annotations

import io
from collections.abc import Sequence
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from ..solver import GOAL_STATE


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _draw_frame(
    board: Sequence[int],
    step_idx: int,
    total_steps: int,
    description: str,
    g: int,
    h: int,
    moved_tile: int | None = None,
    size: int = 360,
    interpolate_from: tuple[int, int] | None = None,
    progress: float = 1.0,
    goal: Sequence[int] = GOAL_STATE,
) -> Image.Image:
    header_h = 64
    img = Image.new("RGB", (size, size + header_h), (15, 23, 42))
    draw = ImageDraw.Draw(img)

    title_font = _font(15)
    meta_font = _font(12)
    tile_font = _font(42)

    is_goal = tuple(board) == tuple(goal)
    accent = (16, 185, 129) if is_goal else (56, 189, 248)
    draw.text((16, 12), description[:38], fill=(248, 250, 252), font=title_font)
    draw.text(
        (16, 36),
        f"Step {step_idx}/{total_steps}   g={g}   h={h}   f={g + h}",
        fill=accent,
        font=meta_font,
    )

    pad = 18
    grid_px = size - 2 * pad
    cell = grid_px // 3
    draw.rounded_rectangle(
        [pad - 4, header_h + pad - 4, pad + grid_px + 4, header_h + pad + grid_px + 4],
        radius=12,
        fill=(30, 41, 59),
        outline=(51, 65, 85),
        width=2,
    )

    for idx, val in enumerate(board):
        if val == 0:
            continue
        r, c = divmod(idx, 3)
        x = pad + c * cell + 5
        y = header_h + pad + r * cell + 5
        if interpolate_from is not None and moved_tile == val and progress < 1.0:
            sr, sc = divmod(interpolate_from[0], 3)
            sx = pad + sc * cell + 5
            sy = header_h + pad + sr * cell + 5
            eased = progress * progress * (3.0 - 2.0 * progress)
            x = int(round(sx + (x - sx) * eased))
            y = int(round(sy + (y - sy) * eased))

        w = cell - 10
        in_goal_cell = goal[idx] == val
        fill = (16, 185, 129) if (is_goal or in_goal_cell and progress >= 1.0) else (51, 65, 85)
        if moved_tile == val and not is_goal:
            fill = (14, 165, 233)
        draw.rounded_rectangle([x, y, x + w, y + w], radius=10, fill=fill, outline=(148, 163, 184), width=1)
        label = str(val)
        bbox = draw.textbbox((0, 0), label, font=tile_font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((x + w // 2 - tw // 2 - bbox[0], y + w // 2 - th // 2 - bbox[1]), label, fill=(248, 250, 252), font=tile_font)

    return img


def render_solution_gif(
    steps: list[dict[str, Any]],
    size: int = 360,
    goal: Sequence[int] = GOAL_STATE,
) -> bytes:
    """Encode a smooth animated GIF from SolveResult.steps dictionaries."""
    if not steps:
        raise ValueError("Cannot render GIF for empty solution trace.")

    total_steps = max(0, len(steps) - 1)
    frames: list[Image.Image] = []
    durations: list[int] = []

    for i, st in enumerate(steps):
        board = st["board"]
        desc = st.get("description", "State")
        g = int(st.get("g", i))
        h = int(st.get("h", 0))
        moved = st.get("moved_tile")

        if i > 0 and moved is not None:
            prev_board = steps[i - 1]["board"]
            prev_idx = prev_board.index(moved)
            cur_idx = board.index(moved)
            for frac in (0.33, 0.67):
                frames.append(
                    _draw_frame(
                        board, i, total_steps, desc, g, h,
                        moved_tile=moved, size=size,
                        interpolate_from=(prev_idx, cur_idx), progress=frac,
                        goal=goal,
                    )
                )
                durations.append(75)

        frames.append(_draw_frame(board, i, total_steps, desc, g, h, moved_tile=moved, size=size, goal=goal))
        if i == 0:
            durations.append(750)
        elif i == len(steps) - 1:
            durations.append(1600)
        else:
            durations.append(360)

    buf = io.BytesIO()
    frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return buf.getvalue()
