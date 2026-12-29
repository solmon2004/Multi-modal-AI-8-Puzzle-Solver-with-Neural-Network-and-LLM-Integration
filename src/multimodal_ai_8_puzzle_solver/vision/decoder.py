"""3-tier board decoding: Naive Argmax, Hungarian Assignment, and Confidence-Gated Gemini Vision."""

from __future__ import annotations

import base64
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from ..models.inference import TileClassifier
from ..solver import GOAL_STATE, count_inversions, is_solvable, is_valid_permutation
from .detector import detect_board_corners, warp_board
from .segmenter import segment_board_tiles


def _encode_png_bytes(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img_bgr)
    return buf.tobytes() if ok else b""


def _encode_png_b64(img_bgr: np.ndarray) -> str:
    raw = _encode_png_bytes(img_bgr)
    return base64.b64encode(raw).decode("ascii") if raw else ""


def decode_naive(probs: np.ndarray) -> list[int]:
    """Independent argmax per cell (may produce duplicate digits or missing blank)."""
    return [int(np.argmax(probs[i])) for i in range(9)]


def decode_hungarian(probs: np.ndarray) -> tuple[list[int], float]:
    """Maximum joint log-probability exact permutation of {0..8} via linear_sum_assignment."""
    clipped = np.clip(probs.astype(np.float64), 1e-7, 1.0)
    cost = -np.log(clipped)
    row_ind, col_ind = linear_sum_assignment(cost)
    board = [0] * 9
    log_sum = 0.0
    for r, c in zip(row_ind, col_ind, strict=True):
        board[int(r)] = int(c)
        log_sum += float(np.log(clipped[int(r), int(c)]))
    return board, log_sum


@dataclass
class BoardExtractionResult:
    corners: list[list[float]]
    detection_strategy: str
    detection_confidence: float
    image_width: int
    image_height: int
    warped_board_b64: str
    naive_board: list[int]
    hungarian_board: list[int]
    final_board: list[int]
    decoder_mode: str
    per_tile_confidence: list[float]
    min_confidence: float
    flagged_cells: list[int]
    is_valid_permutation: bool
    is_solvable: bool
    inversion_count: int
    escalated_to_gemini: bool
    escalation_reason: str | None
    gemini_used_model: str | None
    gemini_notes: str | None
    gemini_tokens: int
    auto_rotated_deg: int = 0
    tiles: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _score_orientation(
    probs: np.ndarray,
    naive_board: list[int],
    hungarian_log_sum: float,
) -> float:
    """Rank 0/90/180/270 board rotations by joint calibrated confidence and validity."""
    valid_bonus = 2.0 if is_valid_permutation(naive_board) else 0.0
    mean_log_p = hungarian_log_sum / 9.0
    min_naive_p = float(np.min([probs[i, naive_board[i]] for i in range(9)]))
    return valid_bonus + mean_log_p + 0.5 * min_naive_p


def _rotate_warped(warped: np.ndarray, deg: int) -> np.ndarray:
    if deg == 90:
        return cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(warped, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(warped, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return warped


def extract_and_decode_board(
    image_bgr: np.ndarray,
    classifier: TileClassifier,
    gemini_client: Any | None = None,
    decoder_mode: str = "hybrid",
    confidence_threshold: float = 0.85,
    warped_size: int = 288,
    margin_ratio: float = 0.10,
    blank_ink_ratio_threshold: float = 0.015,
    blank_std_threshold: float = 10.0,
    manual_corners: list[list[float]] | None = None,
    use_gemini: bool = True,
    include_gradcam: bool = False,
    goal: list[int] | tuple[int, ...] = GOAL_STATE,
    auto_orient: bool = True,
) -> BoardExtractionResult:
    """Run full CV -> optional auto-orientation -> CNN -> Validation -> optional Gemini pipeline."""
    t0 = time.perf_counter()

    det = detect_board_corners(image_bgr, manual_corners=manual_corners)
    warped = warp_board(image_bgr, det.corners, out_size=warped_size)
    segmented = segment_board_tiles(
        warped,
        margin_ratio=margin_ratio,
        ink_ratio_thresh=blank_ink_ratio_threshold,
        std_thresh=blank_std_threshold,
    )

    batch_u8 = np.stack([t.model_input_u8 for t in segmented], axis=0)
    preds = classifier.predict_batch(batch_u8, include_gradcam=False)
    probs = np.array([p.probs for p in preds], dtype=np.float32)

    naive_board = decode_naive(probs)
    hungarian_board, hungarian_log_sum = decode_hungarian(probs)
    auto_rotated_deg = 0

    # If the initial orientation looks uncertain or invalid, score 90/180/270 locally via ONNX/CNN.
    initial_min_conf = min(float(probs[i, hungarian_board[i]]) for i in range(9))
    needs_orient_check = (
        auto_orient
        and (not is_valid_permutation(naive_board) or initial_min_conf < confidence_threshold)
    )
    if needs_orient_check:
        best_deg = 0
        best_score = _score_orientation(probs, naive_board, hungarian_log_sum)
        best_pack: tuple[np.ndarray, list[Any], list[Any], np.ndarray, list[int], list[int]] | None = None
        for deg in (90, 180, 270):
            cand_warped = _rotate_warped(warped, deg)
            cand_seg = segment_board_tiles(
                cand_warped,
                margin_ratio=margin_ratio,
                ink_ratio_thresh=blank_ink_ratio_threshold,
                std_thresh=blank_std_threshold,
            )
            cand_batch = np.stack([t.model_input_u8 for t in cand_seg], axis=0)
            cand_preds = classifier.predict_batch(cand_batch, include_gradcam=False)
            cand_probs = np.array([p.probs for p in cand_preds], dtype=np.float32)
            cand_naive = decode_naive(cand_probs)
            cand_hung, cand_log_sum = decode_hungarian(cand_probs)
            score = _score_orientation(cand_probs, cand_naive, cand_log_sum)
            # Require a meaningful margin over 0 deg to avoid spurious rotations.
            if score > best_score + 0.35:
                best_score = score
                best_deg = deg
                best_pack = (cand_warped, cand_seg, cand_preds, cand_probs, cand_naive, cand_hung)
        if best_pack is not None:
            warped, segmented, preds, probs, naive_board, hungarian_board = best_pack
            auto_rotated_deg = best_deg
            batch_u8 = np.stack([t.model_input_u8 for t in segmented], axis=0)

    if include_gradcam:
        preds = classifier.predict_batch(batch_u8, include_gradcam=True)

    candidate_board = list(naive_board) if decoder_mode == "naive" else list(hungarian_board)

    per_tile_conf = [round(float(probs[i, candidate_board[i]]), 4) for i in range(9)]
    min_conf = min(per_tile_conf) if per_tile_conf else 0.0

    # Identify cells needing review: low confidence OR naive/hungarian disagreement OR blank heuristic conflict.
    flagged_cells: list[int] = []
    reasons: list[str] = []
    for i in range(9):
        low_c = per_tile_conf[i] < confidence_threshold
        disagree = naive_board[i] != hungarian_board[i]
        blank_conflict = segmented[i].is_likely_blank and candidate_board[i] != 0
        if low_c or disagree or blank_conflict:
            flagged_cells.append(i)

    naive_valid = is_valid_permutation(naive_board)
    cand_valid = is_valid_permutation(candidate_board)
    cand_solvable = is_solvable(candidate_board, goal=goal) if cand_valid else False

    if not naive_valid:
        reasons.append("duplicate/missing digits in raw argmax")
    if flagged_cells:
        reasons.append(f"{len(flagged_cells)} cell(s) below confidence threshold {confidence_threshold:.2f}")
    if cand_valid and not cand_solvable:
        reasons.append("odd inversion parity (possible OCR swap or genuinely unsolvable board)")
    if det.strategy == "full_frame":
        reasons.append("board boundary fell back to full frame")

    should_escalate = (
        decoder_mode == "hybrid"
        and use_gemini
        and bool(reasons)
        and gemini_client is not None
        and getattr(gemini_client, "enabled", False)
    )

    final_board = list(candidate_board)
    escalated = False
    gemini_model: str | None = None
    gemini_notes: str | None = None
    gemini_tokens = 0

    if should_escalate and gemini_client is not None:
        warped_png = _encode_png_bytes(warped)
        cnn_top3 = [
            {
                "cell": i,
                "pred": candidate_board[i],
                "conf": per_tile_conf[i],
                "top3": preds[i].top3,
            }
            for i in range(9)
        ]
        verification = gemini_client.verify_board_vision(
            warped_png,
            flagged_cells=flagged_cells,
            cnn_top3=cnn_top3,
        )
        if verification is not None:
            escalated = True
            gemini_model = verification.get("model")
            gemini_notes = verification.get("reasoning")
            gemini_tokens = int(verification.get("total_tokens", 0))
            v_grid = verification.get("grid")
            if isinstance(v_grid, list) and len(v_grid) == 9 and is_valid_permutation(v_grid):
                final_board = [int(x) for x in v_grid]

    final_valid = is_valid_permutation(final_board)
    final_inv = count_inversions(final_board) if final_valid else -1
    final_solvable = is_solvable(final_board, goal=goal) if final_valid else False

    tiles_payload: list[dict[str, Any]] = []
    for i in range(9):
        tiles_payload.append(
            {
                "index": i,
                "row": i // 3,
                "col": i % 3,
                "predicted": final_board[i],
                "cnn_naive": naive_board[i],
                "cnn_hungarian": hungarian_board[i],
                "confidence": per_tile_conf[i],
                "top3": preds[i].top3,
                "flagged": i in flagged_cells,
                "verified_by_gemini": escalated and (final_board[i] != candidate_board[i] or i in flagged_cells),
                "is_likely_blank": segmented[i].is_likely_blank,
                "ink_ratio": segmented[i].ink_ratio,
                "pixel_std": segmented[i].pixel_std,
                "preview_b64": segmented[i].preview_b64,
                "model_input_b64": _encode_png_b64(segmented[i].model_input_u8),
                "gradcam_b64": preds[i].gradcam_b64,
            }
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return BoardExtractionResult(
        corners=[[round(float(x), 2), round(float(y), 2)] for x, y in det.corners],
        detection_strategy=det.strategy,
        detection_confidence=det.confidence,
        image_width=det.image_width,
        image_height=det.image_height,
        warped_board_b64=_encode_png_b64(warped),
        naive_board=naive_board,
        hungarian_board=hungarian_board,
        final_board=final_board,
        decoder_mode=decoder_mode,
        per_tile_confidence=per_tile_conf,
        min_confidence=round(min_conf, 4),
        flagged_cells=flagged_cells,
        is_valid_permutation=final_valid,
        is_solvable=final_solvable,
        inversion_count=final_inv,
        escalated_to_gemini=escalated,
        escalation_reason="; ".join(reasons) if reasons else None,
        gemini_used_model=gemini_model,
        gemini_notes=gemini_notes,
        gemini_tokens=gemini_tokens,
        auto_rotated_deg=auto_rotated_deg,
        tiles=tiles_payload,
        latency_ms=round(elapsed_ms, 2),
    )
