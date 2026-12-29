"""Offline tests for custom dataset building, font splitting, and board rendering."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from multimodal_ai_8_puzzle_solver.data import (
    NPZTileDataset,
    build_all_datasets,
    generate_blank_tiles,
    render_puzzle_board,
    split_font_families,
)
from multimodal_ai_8_puzzle_solver.data.augmentations import augment_tile


def _fake_mnist() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7)
    tr_imgs = rng.integers(0, 255, size=(180, 28, 28), dtype=np.uint8)
    tr_lbls = np.tile(np.arange(1, 9, dtype=np.uint8), 23)[:180]
    te_imgs = rng.integers(0, 255, size=(80, 28, 28), dtype=np.uint8)
    te_lbls = np.tile(np.arange(1, 9, dtype=np.uint8), 10)
    return {
        "train_images": tr_imgs,
        "train_labels": tr_lbls,
        "test_images": te_imgs,
        "test_labels": te_lbls,
    }


def test_font_family_split_is_disjoint() -> None:
    fake_fonts = [
        Path("Arial.ttf"),
        Path("Arial-Bold.ttf"),
        Path("Georgia.ttf"),
        Path("Georgia-Italic.ttf"),
        Path("Courier.ttf"),
        Path("Verdana.ttf"),
        Path("Tahoma.ttf"),
    ]
    split = split_font_families(fake_fonts, seed=42)
    train_names = {p.name for p in split["train"]}
    val_names = {p.name for p in split["val"]}
    test_names = {p.name for p in split["test"]}
    assert train_names.isdisjoint(val_names)
    assert train_names.isdisjoint(test_names)
    assert val_names.isdisjoint(test_names)
    # Bold/regular variants stay in the same split
    assert ("Arial.ttf" in train_names) == ("Arial-Bold.ttf" in train_names)


def test_augment_and_blank_shapes() -> None:
    rng = np.random.default_rng(123)
    blanks = generate_blank_tiles(12, rng, realistic=True)
    assert blanks.shape == (12, 28, 28)
    assert blanks.dtype == np.uint8

    aug = augment_tile(blanks[0], rng, is_blank=False)
    assert aug.shape == (28, 28)
    assert aug.dtype == np.uint8


def test_build_datasets_offline_and_npz_loader(tmp_path: Path) -> None:
    summary = build_all_datasets(
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        manifests_dir=tmp_path / "manifests",
        seed=42,
        val_ratio=0.2,
        max_train_per_class=10,
        max_test_per_class=5,
        printed_train_per_class=4,
        printed_val_per_class=2,
        printed_test_per_class=2,
        blank_train=16,
        blank_val=6,
        blank_test=6,
        mnist_data=_fake_mnist(),
    )
    assert summary["multidomain"]["num_classes"] == 9
    assert (tmp_path / "processed" / "multidomain_dataset.npz").is_file()
    assert (tmp_path / "processed" / "vanilla_mnist_dataset.npz").is_file()

    ds = NPZTileDataset(tmp_path / "processed" / "multidomain_dataset.npz", split="train")
    x, y, dom = ds[0]
    assert tuple(x.shape) == (1, 28, 28)
    assert 0 <= y <= 8
    assert dom in {0, 1, 2}


def test_render_puzzle_board_styles() -> None:
    board = (1, 2, 3, 4, 5, 6, 7, 8, 0)
    for style in ("clean_printed", "dark_theme", "wood", "skewed_photo", "noisy_shadow"):
        img = render_puzzle_board(board, style=style, size=240, seed=1)
        assert img.ndim == 3 and img.shape[2] == 3
        assert img.shape[0] >= 240 and img.shape[1] >= 240
