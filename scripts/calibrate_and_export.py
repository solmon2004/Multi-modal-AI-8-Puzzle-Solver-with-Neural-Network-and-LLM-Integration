"""Fit temperature scaling, generate diagnostic figures, export ONNX, and verify parity."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from multimodal_ai_8_puzzle_solver.config import find_project_root
from multimodal_ai_8_puzzle_solver.data import NPZTileDataset
from multimodal_ai_8_puzzle_solver.models import (
    GradCAM,
    build_model,
    export_to_onnx,
    fit_temperature,
    plot_confusion_matrix,
    plot_reliability_diagram,
    save_temperature,
    verify_onnx_parity,
)


def _confusion_matrix(preds: np.ndarray, labels: np.ndarray, num_classes: int = 9) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(labels, preds, strict=True):
        cm[int(t), int(p)] += 1
    return cm


def _save_gradcam_showcase(model: torch.nn.Module, test_ds: NPZTileDataset, out_path: Path) -> None:
    if getattr(model, "gradcam_layer", None) is None:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cam = GradCAM(model)
    fig, axes = plt.subplots(2, 9, figsize=(12, 3.3))
    fig.patch.set_facecolor("#0f172a")
    for cls in range(9):
        idxs = np.where(test_ds.labels == cls)[0]
        ax_top, ax_bot = axes[0, cls], axes[1, cls]
        ax_top.axis("off")
        ax_bot.axis("off")
        if len(idxs) == 0:
            continue
        tile = test_ds.images[idxs[0]]
        inp = torch.from_numpy(tile.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
        heatmap = cam.generate(inp, target_class=cls)
        ax_top.imshow(tile, cmap="gray", vmin=0, vmax=255)
        ax_top.set_title("0 (B)" if cls == 0 else str(cls), color="#f8fafc", fontsize=9)
        ax_bot.imshow(tile, cmap="gray", vmin=0, vmax=255)
        ax_bot.imshow(heatmap, cmap="turbo", alpha=0.45)
    plt.suptitle("Grad-CAM Spatial Attribution Across Classes", color="#f8fafc", fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate checkpoint and export to ONNX.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--docs-dir", type=Path, default=None)
    args = parser.parse_args()

    root = find_project_root()
    ckpt_path = args.checkpoint or (root / "models" / "best_model.pt")
    dataset_path = args.dataset or (root / "data" / "processed" / "multidomain_dataset.npz")
    output_dir = args.output_dir or (root / "models")
    docs_dir = args.docs_dir or (root / "docs" / "benchmarks")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["model_name"], num_classes=9, dropout=float(ckpt.get("dropout", 0.25)))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    val_ds = NPZTileDataset(dataset_path, split="val")
    test_ds = NPZTileDataset(dataset_path, split="test")
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    def _collect(loader: DataLoader[object]) -> tuple[np.ndarray, np.ndarray]:
        logits_all, labels_all = [], []
        with torch.no_grad():
            for x, y, _ in loader:
                logits_all.append(model(x).numpy())
                labels_all.append(y.numpy())
        return np.concatenate(logits_all), np.concatenate(labels_all)

    val_logits, val_labels = _collect(val_loader)
    test_logits, test_labels = _collect(test_loader)

    cal = fit_temperature(val_logits, val_labels, n_bins=15)
    save_temperature(output_dir / "temperature.json", cal)
    plot_reliability_diagram(
        cal,
        docs_dir / "reliability_diagram.png",
        title=f"Temperature Calibration — {ckpt['model_name']} ({ckpt.get('dataset_name', 'multidomain')})",
    )

    test_preds = np.argmax(test_logits, axis=1)
    cm = _confusion_matrix(test_preds, test_labels)
    plot_confusion_matrix(
        cm,
        docs_dir / "confusion_matrix.png",
        title=f"Confusion Matrix — {ckpt['model_name']} ({ckpt.get('dataset_name', 'multidomain')})",
    )
    _save_gradcam_showcase(model, test_ds, docs_dir / "gradcam_showcase.png")

    onnx_path = output_dir / "best_model.onnx"
    export_to_onnx(model, onnx_path)
    sample_inputs = (test_ds.images[:64].astype(np.float32) / 255.0)[:, None, :, :]
    parity = verify_onnx_parity(model, onnx_path, sample_inputs)

    # Measure CPU PyTorch vs. ONNX Runtime board-batch (9 tiles) latency.
    batch9 = sample_inputs[:9]
    with torch.no_grad():
        for _ in range(10):
            _ = model(torch.from_numpy(batch9))
        t0 = time.perf_counter()
        for _ in range(100):
            _ = model(torch.from_numpy(batch9))
        pt_ms = (time.perf_counter() - t0) * 10.0

    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    for _ in range(10):
        _ = sess.run(["logits"], {"input": batch9})
    t0 = time.perf_counter()
    for _ in range(100):
        _ = sess.run(["logits"], {"input": batch9})
    ort_ms = (time.perf_counter() - t0) * 10.0

    report = {
        "checkpoint": str(ckpt_path.name),
        "model_name": ckpt["model_name"],
        "temperature": cal["temperature"],
        "ece_before": cal["ece_before"],
        "ece_after": cal["ece_after"],
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
        "pt_latency_9tiles_ms": round(pt_ms, 3),
        "onnx_latency_9tiles_ms": round(ort_ms, 3),
        "parity": parity,
    }
    (docs_dir / "calibration_and_export.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
