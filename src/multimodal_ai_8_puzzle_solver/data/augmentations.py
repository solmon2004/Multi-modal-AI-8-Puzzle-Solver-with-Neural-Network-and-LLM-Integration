"""Realistic tile-level augmentations simulating camera captures and screenshots."""

from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image, ImageFilter


def _add_border_artifact(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Optionally overlay thin grid/tile border lines along 1-4 cell edges."""
    h, w = img.shape
    out = img.copy()
    thickness = int(rng.integers(1, 3))
    intensity = float(rng.uniform(120, 245))
    edges = rng.choice(["top", "bottom", "left", "right"], size=int(rng.integers(1, 5)), replace=False)
    for edge in edges:
        if edge == "top":
            out[:thickness, :] = np.maximum(out[:thickness, :], intensity)
        elif edge == "bottom":
            out[h - thickness :, :] = np.maximum(out[h - thickness :, :], intensity)
        elif edge == "left":
            out[:, :thickness] = np.maximum(out[:, :thickness], intensity)
        elif edge == "right":
            out[:, w - thickness :] = np.maximum(out[:, w - thickness :], intensity)
    return out


def _add_lighting_gradient(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply smooth directional shadow / uneven illumination."""
    h, w = img.shape
    angle = float(rng.uniform(0, 2 * math.pi))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx = (xx / max(1, w - 1)) - 0.5
    yy = (yy / max(1, h - 1)) - 0.5
    grad = xx * math.cos(angle) + yy * math.sin(angle)
    strength = float(rng.uniform(12.0, 55.0))
    bias = float(rng.uniform(-18.0, 22.0))
    return np.clip(img + grad * strength + bias, 0.0, 255.0)


def _apply_affine(img: np.ndarray, rng: np.random.Generator, size: int = 28) -> np.ndarray:
    """Apply small rotation, scale, and shift."""
    pil = Image.fromarray(img.astype(np.uint8))
    angle = float(rng.uniform(-12.0, 12.0))
    scale = float(rng.uniform(0.84, 1.12))
    shift_x = float(rng.uniform(-2.5, 2.5))
    shift_y = float(rng.uniform(-2.5, 2.5))

    rad = math.radians(angle)
    cos_a = math.cos(rad) / scale
    sin_a = math.sin(rad) / scale
    cx = cy = size / 2.0
    a = cos_a
    b = -sin_a
    d = sin_a
    e = cos_a
    c = cx - a * (cx + shift_x) - b * (cy + shift_y)
    f = cy - d * (cx + shift_x) - e * (cy + shift_y)
    warped = pil.transform(
        (size, size),
        Image.Transform.AFFINE,
        (a, b, c, d, e, f),
        resample=Image.Resampling.BILINEAR,
        fillcolor=int(np.median(img)),
    )
    return np.asarray(warped, dtype=np.float32)


def _jpeg_compress(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulate mild-to-strong JPEG compression artifacts."""
    buf = io.BytesIO()
    quality = int(rng.integers(25, 80))
    Image.fromarray(img.astype(np.uint8)).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("L"), dtype=np.float32)


def augment_tile(
    tile: np.ndarray,
    rng: np.random.Generator,
    is_blank: bool = False,
    allow_invert: bool = True,
) -> np.ndarray:
    """Apply realistic corruptions to a single 28x28 uint8 tile image."""
    img = tile.astype(np.float32)

    if not is_blank and rng.random() < 0.80:
        img = _apply_affine(img, rng, size=img.shape[0])

    if not is_blank and rng.random() < 0.35:
        radius = float(rng.uniform(0.3, 1.0))
        img = np.asarray(
            Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).filter(
                ImageFilter.GaussianBlur(radius=radius)
            ),
            dtype=np.float32,
        )

    if rng.random() < 0.55:
        alpha = float(rng.uniform(0.55, 1.35))
        beta = float(rng.uniform(-20.0, 35.0))
        img = np.clip(img * alpha + beta, 0.0, 255.0)

    if rng.random() < 0.45:
        img = _add_lighting_gradient(img, rng)

    if rng.random() < 0.28:
        img = _add_border_artifact(img, rng)

    if rng.random() < 0.55:
        sigma = float(rng.uniform(2.0, 14.0))
        img = np.clip(img + rng.normal(0.0, sigma, size=img.shape), 0.0, 255.0)

    if rng.random() < 0.22:
        img = _jpeg_compress(img, rng)

    # Polarity diversity (white-on-black and black-on-white puzzle themes).
    if allow_invert and rng.random() < 0.35:
        img = 255.0 - img

    return np.clip(np.round(img), 0, 255).astype(np.uint8)
