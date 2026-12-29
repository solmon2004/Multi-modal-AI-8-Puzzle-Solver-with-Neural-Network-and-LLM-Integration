"""Cross-platform font discovery and leak-free font-family splitting."""

from __future__ import annotations

import random
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_SEARCH_DIRS: tuple[Path, ...] = (
    Path("C:/Windows/Fonts"),
    Path("/usr/share/fonts"),
    Path("/usr/local/share/fonts"),
    Path("/Library/Fonts"),
    Path("/System/Library/Fonts"),
)

# Skip known symbol/emoji/non-Latin fonts that do not draw recognizable digits.
_EXCLUDED_KEYWORDS: tuple[str, ...] = (
    "wingding",
    "webding",
    "symbol",
    "marlett",
    "dingbat",
    "emoji",
    "holomdl",
    "segmdl",
    "segoeuiemoji",
    "seguisym",
    "mtr",
    "bookshelf",
    "opens__",
)


def _normalize_family_key(font_path: Path) -> str:
    """Group bold/italic/regular variants into a single family key to avoid leakage."""
    stem = font_path.stem.lower()
    stem = re.sub(r"[-_ ]?(bold|italic|oblique|regular|light|medium|semibold|black|thin|bd|it|bi|z|i|b)$", "", stem)
    stem = re.sub(r"[^a-z0-9]+", "", stem)
    return stem or font_path.stem.lower()


def _renders_valid_digits(font_path: Path) -> bool:
    """Verify the font renders distinct, non-empty glyphs for digits 1..8."""
    try:
        font = ImageFont.truetype(str(font_path), size=24)
    except Exception:
        return False

    arrays: list[np.ndarray] = []
    for digit in range(1, 9):
        canvas = Image.new("L", (32, 32), 0)
        draw = ImageDraw.Draw(canvas)
        try:
            bbox = draw.textbbox((0, 0), str(digit), font=font)
        except Exception:
            return False
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        if w < 3 or h < 8:
            return False
        draw.text((16 - w // 2 - bbox[0], 16 - h // 2 - bbox[1]), str(digit), fill=255, font=font)
        arr = np.asarray(canvas, dtype=np.float32)
        if arr.sum() < 400:
            return False
        arrays.append(arr)

    # Reject fonts where distinct digits collapse to identical missing-glyph boxes.
    for i in range(len(arrays)):
        for j in range(i + 1, len(arrays)):
            if float(np.mean(np.abs(arrays[i] - arrays[j]))) < 1.5:
                return False
    return True


def discover_digit_fonts(max_fonts: int = 80) -> list[Path]:
    """Discover installed TTF/OTF fonts capable of cleanly rendering digits 1..8."""
    candidates: list[Path] = []
    seen_paths: set[str] = set()

    for base in FONT_SEARCH_DIRS:
        if not base.is_dir():
            continue
        for pattern in ("*.ttf", "*.otf"):
            for path in sorted(base.rglob(pattern)):
                key = str(path.resolve()).lower()
                if key in seen_paths:
                    continue
                lower_name = path.name.lower()
                if any(bad in lower_name for bad in _EXCLUDED_KEYWORDS):
                    continue
                seen_paths.add(key)
                candidates.append(path)

    valid: list[Path] = []
    for font_path in candidates:
        if _renders_valid_digits(font_path):
            valid.append(font_path)
            if len(valid) >= max_fonts:
                break
    return valid


def split_font_families(
    fonts: list[Path],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[Path]]:
    """Split fonts by family key so test fonts are unseen variants and families."""
    if not fonts:
        return {"train": [], "val": [], "test": []}

    families: dict[str, list[Path]] = {}
    for fp in fonts:
        key = _normalize_family_key(fp)
        families.setdefault(key, []).append(fp)

    keys = sorted(families.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)

    n_fam = len(keys)
    if n_fam < 3:
        # Degenerate tiny font environment: ensure all splits stay non-empty.
        return {"train": list(fonts), "val": list(fonts), "test": list(fonts)}

    n_train = max(1, int(round(n_fam * train_ratio)))
    n_val = max(1, int(round(n_fam * val_ratio)))
    if n_train + n_val >= n_fam:
        n_train = max(1, n_fam - 2)
        n_val = 1

    train_keys = keys[:n_train]
    val_keys = keys[n_train : n_train + n_val]
    test_keys = keys[n_train + n_val :]

    return {
        "train": [p for k in train_keys for p in sorted(families[k])],
        "val": [p for k in val_keys for p in sorted(families[k])],
        "test": [p for k in test_keys for p in sorted(families[k])],
    }
