"""OpenCV board localization, tile segmentation, and constraint-aware decoding."""

from .decoder import (
    BoardExtractionResult,
    decode_hungarian,
    decode_naive,
    extract_and_decode_board,
)
from .detector import (
    DetectionResult,
    detect_board_corners,
    order_corners,
    warp_board,
)
from .segmenter import SegmentedTile, segment_board_tiles

__all__ = [
    "BoardExtractionResult",
    "DetectionResult",
    "SegmentedTile",
    "decode_hungarian",
    "decode_naive",
    "detect_board_corners",
    "extract_and_decode_board",
    "order_corners",
    "segment_board_tiles",
    "warp_board",
]
