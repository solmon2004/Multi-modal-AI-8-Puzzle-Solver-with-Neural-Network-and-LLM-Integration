"""Tests for OpenCV board detection, tile segmentation, and 3-tier decoding."""

from __future__ import annotations

import numpy as np

from multimodal_ai_8_puzzle_solver.data import render_puzzle_board
from multimodal_ai_8_puzzle_solver.models import TilePrediction
from multimodal_ai_8_puzzle_solver.solver import is_valid_permutation
from multimodal_ai_8_puzzle_solver.vision import (
    decode_hungarian,
    decode_naive,
    detect_board_corners,
    extract_and_decode_board,
    order_corners,
    segment_board_tiles,
    warp_board,
)


class _StubClassifier:
    """Deterministic stub returning crafted calibrated probability matrices."""

    def __init__(self, probs: np.ndarray) -> None:
        self._probs = probs

    def predict_batch(self, tiles_u8: np.ndarray, include_gradcam: bool = False) -> list[TilePrediction]:
        out: list[TilePrediction] = []
        for i in range(len(tiles_u8)):
            p = self._probs[i]
            top_idx = np.argsort(p)[::-1][:3]
            out.append(
                TilePrediction(
                    predicted_class=int(top_idx[0]),
                    confidence=float(p[top_idx[0]]),
                    probs=[float(v) for v in p],
                    top3=[{"digit": int(k), "prob": float(p[k])} for k in top_idx],
                    gradcam_b64=None,
                )
            )
        return out


class _StubGemini:
    enabled = True

    def __init__(self, corrected_grid: list[int]) -> None:
        self._grid = corrected_grid
        self.calls = 0

    def verify_board_vision(self, warped_board_png: bytes, flagged_cells: list[int], cnn_top3: list[dict]) -> dict:
        self.calls += 1
        return {
            "grid": self._grid,
            "model": "mock-gemini",
            "reasoning": "Resolved duplicate digit via visual inspection.",
            "total_tokens": 120,
        }


def test_order_corners() -> None:
    pts = np.array([[200, 210], [10, 15], [205, 12], [18, 220]], dtype=np.float32)
    ordered = order_corners(pts)
    assert ordered[0].tolist() == [10, 15]
    assert ordered[1].tolist() == [205, 12]
    assert ordered[2].tolist() == [200, 210]
    assert ordered[3].tolist() == [18, 220]


def test_detect_warp_segment_on_rendered_board() -> None:
    board = (1, 2, 3, 4, 5, 6, 7, 8, 0)
    img = render_puzzle_board(board, style="clean_printed", size=360, seed=5)
    det = detect_board_corners(img)
    assert det.strategy in {"contour", "hough"}
    warped = warp_board(img, det.corners, out_size=288)
    assert warped.shape == (288, 288, 3)

    tiles = segment_board_tiles(warped)
    assert len(tiles) == 9
    assert tiles[8].is_likely_blank is True
    assert tiles[0].is_likely_blank is False


def test_hungarian_repairs_duplicate_digits() -> None:
    # Cell 0 and cell 1 both narrowly predict digit 1, though cell 1 has strong mass on 2.
    probs = np.full((9, 9), 0.01, dtype=np.float32)
    target = [1, 2, 3, 4, 5, 6, 7, 8, 0]
    for i, d in enumerate(target):
        probs[i, d] = 0.92
    # Force duplicate argmax at cell 1: p(1)=0.47, p(2)=0.45
    probs[1] = 0.01
    probs[1, 1] = 0.47
    probs[1, 2] = 0.45

    naive = decode_naive(probs)
    hung, _ = decode_hungarian(probs)
    assert not is_valid_permutation(naive)
    assert is_valid_permutation(hung)
    assert hung == target


def test_hybrid_escalates_only_when_uncertain() -> None:
    board_img = render_puzzle_board((1, 2, 3, 4, 5, 6, 7, 8, 0), style="clean_printed", size=300, seed=2)
    # High confidence clean board -> no escalation
    hi = np.full((9, 9), 0.002, dtype=np.float32)
    for i, d in enumerate([1, 2, 3, 4, 5, 6, 7, 8, 0]):
        hi[i, d] = 0.984
    g1 = _StubGemini([1, 2, 3, 4, 5, 6, 7, 8, 0])
    res_hi = extract_and_decode_board(board_img, _StubClassifier(hi), gemini_client=g1, confidence_threshold=0.85)  # type: ignore[arg-type]
    assert res_hi.final_board == [1, 2, 3, 4, 5, 6, 7, 8, 0]
    assert not res_hi.escalated_to_gemini
    assert g1.calls == 0

    # Low confidence cell -> escalates to Gemini and adopts verified grid
    lo = hi.copy()
    lo[3] = 0.05
    lo[3, 4] = 0.55
    lo[3, 5] = 0.40
    g2 = _StubGemini([1, 2, 3, 4, 5, 6, 7, 8, 0])
    res_lo = extract_and_decode_board(board_img, _StubClassifier(lo), gemini_client=g2, confidence_threshold=0.85)  # type: ignore[arg-type]
    assert res_lo.escalated_to_gemini
    assert g2.calls == 1
    assert 3 in res_lo.flagged_cells


def test_auto_orientation_selects_upright_rotation() -> None:
    class _OrientStub:
        """Returns high-confidence valid permutation only when top-left cell matches upright digit '1'."""

        def __init__(self) -> None:
            self.calls = 0

        def predict_batch(self, tiles_u8: np.ndarray, include_gradcam: bool = False) -> list[TilePrediction]:
            self.calls += 1
            # Call 1 (0 deg) is uncertain/duplicate; call 2 (90 deg CW) is clean valid permutation.
            if self.calls == 1:
                probs = np.full((9, 9), 0.11, dtype=np.float32)
                probs[:, 1] = 0.25
            else:
                probs = np.full((9, 9), 0.002, dtype=np.float32)
                target = [1, 2, 3, 4, 5, 6, 7, 8, 0]
                if self.calls == 2:
                    for i, d in enumerate(target):
                        probs[i, d] = 0.984
                else:
                    probs[:, 2] = 0.30
            out: list[TilePrediction] = []
            for i in range(9):
                p = probs[i]
                top_idx = np.argsort(p)[::-1][:3]
                out.append(
                    TilePrediction(
                        predicted_class=int(top_idx[0]),
                        confidence=float(p[top_idx[0]]),
                        probs=[float(v) for v in p],
                        top3=[{"digit": int(k), "prob": float(p[k])} for k in top_idx],
                    )
                )
            return out

    board_img = render_puzzle_board((1, 2, 3, 4, 5, 6, 7, 8, 0), style="clean_printed", size=300, seed=9)
    res = extract_and_decode_board(board_img, _OrientStub(), auto_orient=True, use_gemini=False)  # type: ignore[arg-type]
    assert res.auto_rotated_deg == 90
    assert res.final_board == [1, 2, 3, 4, 5, 6, 7, 8, 0]
