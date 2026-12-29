"""3x3 grid slicing, blank-cell heuristics, polarity normalization, and MNIST-style centering."""

from __future__ import annotations

import base64
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class SegmentedTile:
    index: int
    raw_bgr: np.ndarray
    model_input_u8: np.ndarray  # 28x28 uint8 aligned with classifier training
    preview_b64: str
    ink_ratio: float
    pixel_std: float
    is_likely_blank: bool


def _encode_png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _center_digit_mnist_style(binary_fg: np.ndarray, gray_fg: np.ndarray, out_size: int = 28) -> np.ndarray:
    """Crop tightly around foreground glyph, fit inside 20x20, and center via center of mass."""
    ys, xs = np.where(binary_fg > 0)
    if len(xs) == 0:
        return np.zeros((out_size, out_size), dtype=np.uint8)

    x0, x1 = int(np.min(xs)), int(np.max(xs)) + 1
    y0, y1 = int(np.min(ys)), int(np.max(ys)) + 1
    crop = gray_fg[y0:y1, x0:x1]
    ch, cw = crop.shape
    if ch == 0 or cw == 0:
        return np.zeros((out_size, out_size), dtype=np.uint8)

    target_box = 20.0
    scale = target_box / float(max(ch, cw))
    new_w = max(1, min(20, int(round(cw * scale))))
    new_h = max(1, min(20, int(round(ch * scale))))
    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)

    canvas = np.zeros((out_size, out_size), dtype=np.float32)
    off_x = (out_size - new_w) // 2
    off_y = (out_size - new_h) // 2
    canvas[off_y : off_y + new_h, off_x : off_x + new_w] = resized.astype(np.float32)

    # Shift slightly toward center of mass (clamped to keep digit inside frame).
    mass = float(canvas.sum())
    if mass > 1e-5:
        yy, xx = np.mgrid[0:out_size, 0:out_size]
        cx = float((xx * canvas).sum() / mass)
        cy = float((yy * canvas).sum() / mass)
        dx = float(np.clip((out_size / 2.0) - cx, -3.5, 3.5))
        dy = float(np.clip((out_size / 2.0) - cy, -3.5, 3.5))
        shift_m = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        shifted = cv2.warpAffine(canvas, shift_m, (out_size, out_size), borderValue=0.0)
        canvas = np.asarray(shifted, dtype=np.float32)

    return np.clip(np.round(canvas), 0, 255).astype(np.uint8)


def _preprocess_cell(
    cell_bgr: np.ndarray,
    margin_ratio: float,
    ink_ratio_thresh: float,
    std_thresh: float,
) -> tuple[np.ndarray, float, float, bool]:
    gray = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2GRAY) if cell_bgr.ndim == 3 else cell_bgr.copy()
    h, w = gray.shape
    my = max(2, int(round(h * margin_ratio)))
    mx = max(2, int(round(w * margin_ratio)))
    inner = gray[my : h - my, mx : w - mx]
    if inner.size == 0:
        inner = gray

    pixel_std = float(np.std(inner))
    # Polarity estimation from perimeter pixels of the inner tile crop.
    border_pixels = np.concatenate([inner[0, :], inner[-1, :], inner[:, 0], inner[:, -1]])
    bg_median = float(np.median(border_pixels))
    is_light_bg = bg_median >= 127.0

    # Normalize to bright digit on dark background.
    norm = (255 - inner) if is_light_bg else inner.copy()
    # Subtract mild background floor to neutralize shadows/grain.
    floor = float(np.percentile(norm, 25))
    norm_clean = np.clip((norm.astype(np.float32) - floor) * (255.0 / max(20.0, 255.0 - floor)), 0, 255).astype(np.uint8)

    if pixel_std < std_thresh:
        # Uniform flat tile: preserve flat dark 28x28 so blank class dominates cleanly.
        return np.zeros((28, 28), dtype=np.uint8), 0.0, pixel_std, True

    # Foreground mask using Otsu on normalized tile (skip morphological opening so
    # ultra-thin serif crossbars, e.g. on digit '4', are preserved; connected-component
    # filtering below strips isolated dust specks safely).
    _, fg = cv2.threshold(norm_clean, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Drop thin border-touching slivers caused by residual tile frames.
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    clean_fg = np.zeros_like(fg)
    ih, iw = inner.shape
    for lbl in range(1, num_labels):
        x, y, bw, bh, area = stats[lbl]
        if area < max(12, int(0.004 * ih * iw)):
            continue
        # Reject components that are extremely thin strips along an outer edge.
        touches_edge = x <= 1 or y <= 1 or (x + bw) >= (iw - 1) or (y + bh) >= (ih - 1)
        is_thin = bw <= 3 or bh <= 3 or (max(bw, bh) / max(1, min(bw, bh)) > 7.5)
        if touches_edge and is_thin:
            continue
        clean_fg[labels == lbl] = 255

    ink_ratio = float(np.count_nonzero(clean_fg)) / float(max(1, clean_fg.size))
    if ink_ratio < ink_ratio_thresh:
        return np.zeros((28, 28), dtype=np.uint8), ink_ratio, pixel_std, True

    # Keep soft grayscale stroke inside foreground mask for MNIST-like anti-aliasing.
    soft_fg = np.where(clean_fg > 0, norm_clean, 0).astype(np.uint8)
    model_input = _center_digit_mnist_style(clean_fg, soft_fg, out_size=28)
    return model_input, ink_ratio, pixel_std, False


def segment_board_tiles(
    warped_bgr: np.ndarray,
    margin_ratio: float = 0.10,
    ink_ratio_thresh: float = 0.015,
    std_thresh: float = 10.0,
) -> list[SegmentedTile]:
    """Slice a square rectified board image into 9 row-major normalized tiles."""
    h, w = warped_bgr.shape[:2]
    cell_h = h / 3.0
    cell_w = w / 3.0
    tiles: list[SegmentedTile] = []

    for idx in range(9):
        r, c = divmod(idx, 3)
        y0, y1 = int(round(r * cell_h)), int(round((r + 1) * cell_h))
        x0, x1 = int(round(c * cell_w)), int(round((c + 1) * cell_w))
        cell_bgr = warped_bgr[y0:y1, x0:x1]
        model_u8, ink_ratio, pixel_std, is_blank = _preprocess_cell(
            cell_bgr,
            margin_ratio=margin_ratio,
            ink_ratio_thresh=ink_ratio_thresh,
            std_thresh=std_thresh,
        )
        tiles.append(
            SegmentedTile(
                index=idx,
                raw_bgr=cell_bgr,
                model_input_u8=model_u8,
                preview_b64=_encode_png_b64(cell_bgr),
                ink_ratio=round(ink_ratio, 4),
                pixel_std=round(pixel_std, 2),
                is_likely_blank=is_blank,
            )
        )
    return tiles
