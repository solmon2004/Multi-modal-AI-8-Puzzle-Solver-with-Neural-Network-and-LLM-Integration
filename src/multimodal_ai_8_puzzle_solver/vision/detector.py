"""Multi-strategy 8-puzzle board quadrilateral detection and perspective rectification."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DetectionResult:
    corners: np.ndarray  # (4, 2) float32 ordered tl, tr, br, bl
    strategy: str        # "contour" | "hough" | "manual" | "full_frame"
    confidence: float
    image_width: int
    image_height: int


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner coordinates consistently as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[int(np.argmin(s))]     # top-left
    ordered[2] = pts[int(np.argmax(s))]     # bottom-right
    ordered[1] = pts[int(np.argmin(diff))]  # top-right
    ordered[3] = pts[int(np.argmax(diff))]  # bottom-left
    return ordered


def _is_reasonable_quad(pts: np.ndarray, img_w: int, img_h: int) -> bool:
    area = float(cv2.contourArea(pts.astype(np.float32)))
    img_area = float(img_w * img_h)
    if area < 0.12 * img_area or area > 0.99 * img_area:
        return False
    ordered = order_corners(pts)
    widths = [
        float(np.linalg.norm(ordered[1] - ordered[0])),
        float(np.linalg.norm(ordered[2] - ordered[3])),
    ]
    heights = [
        float(np.linalg.norm(ordered[3] - ordered[0])),
        float(np.linalg.norm(ordered[2] - ordered[1])),
    ]
    min_side = min(widths + heights)
    max_side = max(widths + heights)
    if min_side < 40.0:
        return False
    aspect = max_side / max(min_side, 1e-6)
    return aspect <= 1.85


def _grid_evidence_score(gray: np.ndarray, quad: np.ndarray) -> float:
    """Score how strongly a warped quadrilateral exhibits an internal 3x3 grid lattice."""
    size = 180
    dst = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(order_corners(quad), dst)
    warped = cv2.warpPerspective(gray, matrix, (size, size), flags=cv2.INTER_LINEAR)
    edges = cv2.Canny(warped, 45, 130).astype(np.float32) / 255.0

    # Measure edge density along expected 1/3 and 2/3 interior grid lines vs. tile centers.
    band = 7
    def _line_mean(pos: int, vertical: bool) -> float:
        strip = edges[:, max(0, pos - band) : pos + band + 1] if vertical else edges[max(0, pos - band) : pos + band + 1, :]
        # Peak column/row response handles slight perspective bow or thick frames.
        profile = strip.mean(axis=0) if vertical else strip.mean(axis=1)
        return float(np.max(profile)) if profile.size else 0.0

    interior_score = 0.25 * (
        _line_mean(size // 3, True)
        + _line_mean((2 * size) // 3, True)
        + _line_mean(size // 3, False)
        + _line_mean((2 * size) // 3, False)
    )
    border_score = 0.25 * (
        float(edges[:, :8].max(axis=1).mean())
        + float(edges[:, -8:].max(axis=1).mean())
        + float(edges[:8, :].max(axis=0).mean())
        + float(edges[-8:, :].max(axis=0).mean())
    )
    return interior_score + 0.35 * border_score


def _detect_via_contour(gray: np.ndarray) -> np.ndarray | None:
    h, w = gray.shape
    img_area = float(max(1, w * h))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

    candidates: list[np.ndarray] = []
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    thresh_closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    edges = cv2.Canny(blurred, 50, 150)
    edges_closed = cv2.dilate(edges, kernel, iterations=1)

    for binary in (thresh_closed, edges_closed):
        # Use RETR_TREE so an inner 3x3 puzzle frame inside a white card or page border is found.
        contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:24]
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 0.10 * img_area or area > 0.96 * img_area:
                continue
            peri = cv2.arcLength(cnt, True)
            if peri < 100:
                continue
            approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
            quad: np.ndarray | None = None
            if len(approx) == 4 and cv2.isContourConvex(approx):
                pts = approx.reshape(4, 2)
                if _is_reasonable_quad(pts, w, h):
                    quad = order_corners(pts)
            else:
                rect = cv2.minAreaRect(cnt)
                box = cv2.boxPoints(rect)
                if _is_reasonable_quad(box, w, h) and area > 0.78 * float(cv2.contourArea(box)):
                    quad = order_corners(box)
            if quad is None:
                continue
            # Deduplicate nearly identical nested contours (inner/outer edge of same frame stroke).
            if any(float(np.mean(np.linalg.norm(quad - prev, axis=1))) < 6.0 for prev in candidates):
                continue
            candidates.append(quad)

    if not candidates:
        return None

    def _rank_quad(q: np.ndarray) -> float:
        grid_score = _grid_evidence_score(gray, q)
        area_ratio = float(cv2.contourArea(q)) / img_area
        # Slightly penalize quads touching the outer canvas border (often background/desk crop).
        touches_border = (
            float(np.min(q[:, 0])) <= 2.0
            or float(np.min(q[:, 1])) <= 2.0
            or float(np.max(q[:, 0])) >= (w - 3.0)
            or float(np.max(q[:, 1])) >= (h - 3.0)
        )
        border_penalty = 0.25 if touches_border else 0.0
        return grid_score + 0.12 * area_ratio - border_penalty

    candidates.sort(key=_rank_quad, reverse=True)
    return candidates[0]


def _detect_via_lines(gray: np.ndarray) -> np.ndarray | None:
    """Fallback detector using axis-aligned Hough line bounding box for UI screenshots."""
    h, w = gray.shape
    edges = cv2.Canny(gray, 40, 120)
    min_len = int(min(h, w) * 0.30)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=80, minLineLength=min_len, maxLineGap=15)
    if lines is None or len(lines) < 4:
        return None

    xs: list[float] = []
    ys: list[float] = []
    for line in lines[:, 0]:
        x1, y1, x2, y2 = float(line[0]), float(line[1]), float(line[2]), float(line[3])
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        if dx < 12 or dy < 12:
            xs.extend([x1, x2])
            ys.extend([y1, y2])
    if len(xs) < 6 or len(ys) < 6:
        return None

    x0, x1 = float(np.percentile(xs, 3)), float(np.percentile(xs, 97))
    y0, y1 = float(np.percentile(ys, 3)), float(np.percentile(ys, 97))
    quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
    if _is_reasonable_quad(quad, w, h):
        return order_corners(quad)
    return None


def detect_board_corners(
    image_bgr: np.ndarray,
    manual_corners: np.ndarray | list[list[float]] | None = None,
) -> DetectionResult:
    """Locate the 3x3 puzzle board corners using manual override, contour, Hough, or fallback."""
    h, w = image_bgr.shape[:2]
    if manual_corners is not None:
        pts = np.asarray(manual_corners, dtype=np.float32)
        if pts.shape == (4, 2):
            return DetectionResult(
                corners=order_corners(pts),
                strategy="manual",
                confidence=1.0,
                image_width=w,
                image_height=h,
            )

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr

    contour_quad = _detect_via_contour(gray)
    if contour_quad is not None:
        area_ratio = float(cv2.contourArea(contour_quad)) / float(max(1, w * h))
        conf = min(0.98, max(0.65, 0.55 + area_ratio * 0.6))
        return DetectionResult(
            corners=contour_quad,
            strategy="contour",
            confidence=round(conf, 3),
            image_width=w,
            image_height=h,
        )

    line_quad = _detect_via_lines(gray)
    if line_quad is not None:
        return DetectionResult(
            corners=line_quad,
            strategy="hough",
            confidence=0.68,
            image_width=w,
            image_height=h,
        )

    # Full-frame inset fallback so user always gets output plus a nudge to adjust corners.
    pad_x = w * 0.04
    pad_y = h * 0.04
    fallback = np.array(
        [[pad_x, pad_y], [w - pad_x, pad_y], [w - pad_x, h - pad_y], [pad_x, h - pad_y]],
        dtype=np.float32,
    )
    return DetectionResult(
        corners=fallback,
        strategy="full_frame",
        confidence=0.35,
        image_width=w,
        image_height=h,
    )


def warp_board(image_bgr: np.ndarray, corners: np.ndarray, out_size: int = 288) -> np.ndarray:
    """Apply a perspective transform mapping `corners` onto a canonical square image."""
    src = order_corners(corners)
    dst = np.array(
        [[0, 0], [out_size - 1, 0], [out_size - 1, out_size - 1], [0, out_size - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image_bgr, matrix, (out_size, out_size), flags=cv2.INTER_LINEAR)
