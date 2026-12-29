"""Build custom multi-domain and vanilla-MNIST ablation datasets plus demo/eval boards."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from multimodal_ai_8_puzzle_solver.config import find_project_root
from multimodal_ai_8_puzzle_solver.data import (
    build_all_datasets,
    download_mnist,
    generate_sample_collage,
    render_demo_samples,
    render_eval_board_suite,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 8-puzzle digit datasets and board suites.")
    parser.add_argument("--config", type=Path, default=None, help="Path to configs/data.yaml")
    parser.add_argument("--quick", action="store_true", help="Build a smaller fast subset for smoke testing.")
    args = parser.parse_args()

    root = find_project_root()
    cfg_path = args.config or (root / "configs" / "data.yaml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    seed = int(cfg.get("seed", 42))
    raw_dir = root / cfg["mnist"]["raw_dir"]
    processed_dir = root / "data" / "processed"
    manifests_dir = root / "data" / "manifests"
    docs_dir = root / "docs" / "benchmarks"
    samples_dir = root / "data" / "samples"
    eval_dir = root / "data" / "synthetic_eval"

    mnist = download_mnist(raw_dir)
    if args.quick:
        max_tr, max_te = 600, 150
        p_tr, p_va, p_te = 250, 60, 80
        b_tr, b_va, b_te = 450, 100, 120
        boards_per_tier = 6
    else:
        max_tr = int(cfg["mnist"]["max_train_per_class"])
        max_te = int(cfg["mnist"]["max_test_per_class"])
        p_tr = int(cfg["printed"]["train_per_class"])
        p_va = int(cfg["printed"]["val_per_class"])
        p_te = int(cfg["printed"]["test_per_class"])
        b_tr = int(cfg["blank"]["train_count"])
        b_va = int(cfg["blank"]["val_count"])
        b_te = int(cfg["blank"]["test_count"])
        boards_per_tier = int(cfg["eval_boards"]["boards_per_tier"])

    summary = build_all_datasets(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        manifests_dir=manifests_dir,
        seed=seed,
        val_ratio=float(cfg["mnist"]["val_ratio"]),
        max_train_per_class=max_tr,
        max_test_per_class=max_te,
        printed_train_per_class=p_tr,
        printed_val_per_class=p_va,
        printed_test_per_class=p_te,
        blank_train=b_tr,
        blank_val=b_va,
        blank_test=b_te,
        augment_prob=float(cfg["mnist"]["augment_prob"]),
        include_printed_zero=bool(cfg["blank"].get("include_printed_zero", False)),
        mnist_data=mnist,
    )

    collage_path = generate_sample_collage(
        processed_dir / "multidomain_dataset.npz",
        docs_dir / "dataset_samples.png",
        seed=seed,
    )
    render_demo_samples(
        samples_dir,
        seed=seed + 59,
        mnist_test_images=mnist["test_images"],
        mnist_test_labels=mnist["test_labels"],
    )
    render_eval_board_suite(
        eval_dir,
        boards_per_tier=boards_per_tier,
        tiers=tuple(cfg["eval_boards"]["tiers"]),
        seed=seed + 2000,
        mnist_test_images=mnist["test_images"],
        mnist_test_labels=mnist["test_labels"],
    )

    md_splits = summary["multidomain"]["splits"]
    print(f"Built multidomain dataset: train={md_splits['train']['total']}, val={md_splits['val']['total']}, test={md_splits['test']['total']}")
    print(
        f"Fonts split (disjoint families): train={len(summary['font_split']['train'])}, "
        f"val={len(summary['font_split']['val'])}, test={len(summary['font_split']['test'])}"
    )
    print(f"Saved sample collage to {collage_path}")


if __name__ == "__main__":
    main()
