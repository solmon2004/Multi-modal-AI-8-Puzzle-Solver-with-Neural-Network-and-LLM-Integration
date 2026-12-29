"""Render realistic 3x3 8-puzzle boards for demo gallery and OOD evaluation."""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..solver import generate_puzzle, generate_unsolvable_puzzle, is_solvable
from .fonts import discover_digit_fonts, split_font_families


def _load_font(font_path: Path | None, size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    if font_path is not None:
        try:
            return ImageFont.truetype(str(font_path), size=size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def render_puzzle_board(
    board: Sequence[int],
    style: str = "clean_printed",
    size: int = 360,
    font_path: Path | None = None,
    mnist_digits: dict[int, list[np.ndarray]] | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Render a full RGB BGR-order OpenCV image of an 8-puzzle board."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    if style == "dark_theme":
        outer_bg = (18, 24, 38)
        frame_color = (56, 189, 248)
        tile_bg = (30, 41, 59)
        blank_bg = (15, 23, 42)
        text_color = (241, 245, 249)
        border_color = (71, 85, 105)
    elif style == "wood":
        outer_bg = (145, 108, 72)
        frame_color = (92, 62, 34)
        tile_bg = (224, 192, 146)
        blank_bg = (110, 78, 46)
        text_color = (48, 30, 14)
        border_color = (120, 86, 52)
    else:
        outer_bg = (226, 232, 240)
        frame_color = (30, 41, 59)
        tile_bg = (255, 255, 255)
        blank_bg = (203, 213, 225)
        text_color = (15, 23, 42)
        border_color = (100, 116, 139)

    margin = int(size * 0.08)
    grid_size = size - 2 * margin
    cell = grid_size // 3
    img = Image.new("RGB", (size, size), outer_bg)
    draw = ImageDraw.Draw(img)

    # Outer crisp frame (helps realistic quadrilateral detection)
    draw.rectangle(
        [margin - 4, margin - 4, margin + grid_size + 4, margin + grid_size + 4],
        fill=frame_color,
        outline=frame_color,
        width=4,
    )

    font = _load_font(font_path, size=int(cell * 0.56))
    for idx, val in enumerate(board):
        r, c = divmod(idx, 3)
        x0 = margin + c * cell + 3
        y0 = margin + r * cell + 3
        x1 = margin + (c + 1) * cell - 3
        y1 = margin + (r + 1) * cell - 3
        if val == 0:
            draw.rectangle([x0, y0, x1, y1], fill=blank_bg, outline=border_color, width=2)
            continue

        draw.rectangle([x0, y0, x1, y1], fill=tile_bg, outline=border_color, width=2)
        if style == "handwritten_mnist" and mnist_digits and mnist_digits.get(val):
            glyph = rng.choice(mnist_digits[val])
            # Place dark handwritten ink onto light tile
            inv = 255 - glyph
            g_rgb = np.stack([inv, inv, inv], axis=-1)
            pad = int(cell * 0.14)
            tw = max(8, (x1 - x0) - 2 * pad)
            th = max(8, (y1 - y0) - 2 * pad)
            g_img = Image.fromarray(g_rgb).resize((tw, th), resample=Image.Resampling.BILINEAR)
            img.paste(g_img, (x0 + pad, y0 + pad))
        else:
            label = str(val)
            bbox = draw.textbbox((0, 0), label, font=font)
            tw = int(bbox[2] - bbox[0])
            th = int(bbox[3] - bbox[1])
            cx = (x0 + x1) // 2 - tw // 2 - bbox[0]
            cy = (y0 + y1) // 2 - th // 2 - bbox[1]
            draw.text((cx, cy), label, fill=text_color, font=font)

    rgb = np.asarray(img, dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # Apply camera perspective & photometric effects on harder tiers.
    if style in {"skewed_photo", "noisy_shadow"}:
        pad_bg = (
            np.full((size + 90, size + 90, 3), (185, 192, 200), dtype=np.uint8)
            if style == "skewed_photo"
            else np.full((size + 90, size + 90, 3), (62, 68, 78), dtype=np.uint8)
        )
        pad_bg[45 : 45 + size, 45 : 45 + size] = bgr
        h, w = pad_bg.shape[:2]
        src = np.array(
            [[45.0, 45.0], [45.0 + size, 45.0], [45.0 + size, 45.0 + size], [45.0, 45.0 + size]],
            dtype=np.float32,
        )
        jitter = 26 if style == "skewed_photo" else 18
        dst = src + np_rng.uniform(-jitter, jitter, size=(4, 2)).astype(np.float32)
        matrix = cv2.getPerspectiveTransform(src, dst)
        bgr = cv2.warpPerspective(
            pad_bg,
            matrix,
            (w, h),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(150, 155, 160),
        )
        # Mild directional shadow + noise
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        shadow = ((xx / w) - 0.5) * (45.0 if style == "noisy_shadow" else 22.0)
        shadow += ((yy / h) - 0.5) * (35.0 if style == "noisy_shadow" else 15.0)
        noise_sigma = 11.0 if style == "noisy_shadow" else 4.0
        noisy = bgr.astype(np.float32) + shadow[:, :, None] + np_rng.normal(0, noise_sigma, size=bgr.shape)
        bgr = np.clip(noisy, 0, 255).astype(np.uint8)
        if style == "noisy_shadow":
            bgr = cv2.GaussianBlur(bgr, (3, 3), 0.7)

    return bgr


def _collect_mnist_digit_bank(mnist_test_images: np.ndarray, mnist_test_labels: np.ndarray) -> dict[int, list[np.ndarray]]:
    bank: dict[int, list[np.ndarray]] = {}
    for digit in range(1, 9):
        idxs = np.where(mnist_test_labels == digit)[0][:250]
        bank[digit] = [mnist_test_images[i] for i in idxs]
    return bank


def render_demo_samples(
    samples_dir: Path,
    seed: int = 101,
    mnist_test_images: np.ndarray | None = None,
    mnist_test_labels: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Generate a curated gallery of demo boards committed in data/samples/."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    fonts = discover_digit_fonts(max_fonts=40)
    font_split = split_font_families(fonts, seed=42)
    eval_fonts = font_split["test"] or fonts
    bank = (
        _collect_mnist_digit_bank(mnist_test_images, mnist_test_labels)
        if mnist_test_images is not None and mnist_test_labels is not None
        else None
    )

    specs: list[dict[str, Any]] = [
        {"id": "clean_light", "title": "Clean Light Grid", "style": "clean_printed", "board": list(generate_puzzle(10, seed=seed + 1, exact=True))},
        {"id": "dark_ui", "title": "Dark Mode UI", "style": "dark_theme", "board": list(generate_puzzle(12, seed=seed + 2, exact=True))},
        {"id": "wooden_classic", "title": "Wooden Tiles", "style": "wood", "board": list(generate_puzzle(14, seed=seed + 3, exact=True))},
        {"id": "skewed_photo", "title": "Skewed Photo", "style": "skewed_photo", "board": list(generate_puzzle(11, seed=seed + 4, exact=True))},
        {"id": "noisy_shadow", "title": "Noisy Shadow", "style": "noisy_shadow", "board": list(generate_puzzle(13, seed=seed + 5, exact=True))},
        {"id": "unsolvable_parity", "title": "Unsolvable (Odd Parity)", "style": "clean_printed", "board": list(generate_unsolvable_puzzle(seed=seed + 6))},
    ]
    if bank is not None:
        specs.insert(
            3,
            {
                "id": "handwritten_mnist",
                "title": "Handwritten MNIST Board",
                "style": "handwritten_mnist",
                "board": list(generate_puzzle(9, seed=seed + 7, exact=True)),
            },
        )

    manifest: list[dict[str, Any]] = []
    for idx, spec in enumerate(specs):
        font_path = eval_fonts[idx % len(eval_fonts)] if eval_fonts else None
        img = render_puzzle_board(
            spec["board"],
            style=spec["style"],
            font_path=font_path,
            mnist_digits=bank,
            seed=seed + idx * 17,
        )
        filename = f"{spec['id']}.png"
        cv2.imwrite(str(samples_dir / filename), img)
        manifest.append(
            {
                "id": spec["id"],
                "title": spec["title"],
                "style": spec["style"],
                "filename": filename,
                "board": spec["board"],
                "solvable": is_solvable(spec["board"]),
                "source": "synthetic_demo",
            }
        )

    (samples_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def render_eval_board_suite(
    eval_dir: Path,
    boards_per_tier: int = 20,
    tiers: Sequence[str] = ("clean_printed", "dark_theme", "handwritten_mnist", "skewed_photo", "noisy_shadow"),
    seed: int = 2026,
    mnist_test_images: np.ndarray | None = None,
    mnist_test_labels: np.ndarray | None = None,
) -> dict[str, Any]:
    """Generate synthetic OOD evaluation boards using strictly unseen test fonts & MNIST test split."""
    eval_dir.mkdir(parents=True, exist_ok=True)
    fonts = discover_digit_fonts(max_fonts=80)
    font_split = split_font_families(fonts, seed=42)
    test_fonts = font_split["test"] or fonts
    bank = (
        _collect_mnist_digit_bank(mnist_test_images, mnist_test_labels)
        if mnist_test_images is not None and mnist_test_labels is not None
        else None
    )

    records: list[dict[str, Any]] = []
    rng = random.Random(seed)
    for tier in tiers:
        if tier == "handwritten_mnist" and bank is None:
            continue
        tier_dir = eval_dir / tier
        tier_dir.mkdir(parents=True, exist_ok=True)
        for i in range(boards_per_tier):
            depth = rng.randint(6, 18)
            board = list(generate_puzzle(depth, seed=rng.randint(0, 1_000_000), exact=False))
            font_path = (
                test_fonts[(i + sum(ord(ch) for ch in tier)) % len(test_fonts)]
                if test_fonts
                else None
            )
            img = render_puzzle_board(
                board,
                style=tier,
                font_path=font_path,
                mnist_digits=bank,
                seed=seed + i * 31 + len(tier),
            )
            rel_path = f"{tier}/board_{i:03d}.png"
            cv2.imwrite(str(eval_dir / rel_path), img)
            records.append(
                {
                    "id": f"{tier}_{i:03d}",
                    "tier": tier,
                    "path": rel_path,
                    "board": board,
                    "solvable": is_solvable(board),
                    "font": font_path.name if font_path else "default",
                }
            )

    payload = {"seed": seed, "source": "synthetic_ood_unseen_fonts", "boards": records}
    (eval_dir / "manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_real_eval_manifest(real_eval_dir: Path) -> list[dict[str, Any]]:
    """Load user-provided real photograph evaluation items from data/real_eval/labels.json."""
    labels_file = real_eval_dir / "labels.json"
    if not labels_file.is_file():
        return []
    raw = json.loads(labels_file.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("boards", [])
    valid: list[dict[str, Any]] = []
    for entry in items:
        img_path = real_eval_dir / str(entry.get("filename", ""))
        board = entry.get("board", [])
        if img_path.is_file() and isinstance(board, list) and len(board) == 9:
            valid.append(
                {
                    "id": entry.get("id", img_path.stem),
                    "path": img_path,
                    "board": [int(x) for x in board],
                    "note": str(entry.get("note", "")),
                    "source": "real_photo_ood",
                }
            )
    return valid
