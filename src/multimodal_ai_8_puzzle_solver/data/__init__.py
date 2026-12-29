"""Custom multi-domain MNIST dataset pipeline for 8-Puzzle digit recognition."""

from .board_renderer import (
    load_real_eval_manifest,
    render_demo_samples,
    render_eval_board_suite,
    render_puzzle_board,
)
from .dataset import (
    NPZTileDataset,
    build_all_datasets,
    download_mnist,
    generate_blank_tiles,
    generate_printed_tiles,
    generate_sample_collage,
)
from .fonts import discover_digit_fonts, split_font_families

__all__ = [
    "NPZTileDataset",
    "build_all_datasets",
    "discover_digit_fonts",
    "download_mnist",
    "generate_blank_tiles",
    "generate_printed_tiles",
    "generate_sample_collage",
    "load_real_eval_manifest",
    "render_demo_samples",
    "render_eval_board_suite",
    "render_puzzle_board",
    "split_font_families",
]
