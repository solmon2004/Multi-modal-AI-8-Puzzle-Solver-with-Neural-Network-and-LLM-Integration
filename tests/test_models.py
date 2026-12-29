"""Tests for PyTorch architectures, temperature scaling, Grad-CAM, and ONNX export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from multimodal_ai_8_puzzle_solver.models import (
    GradCAM,
    TileClassifier,
    build_model,
    count_parameters,
    expected_calibration_error,
    export_to_onnx,
    fit_temperature,
    save_temperature,
    verify_onnx_parity,
)


@pytest.mark.parametrize("name", ["mlp", "cnn", "resnet"])
def test_model_forward_shapes(name: str) -> None:
    model = build_model(name, num_classes=9)
    x = torch.randn(4, 1, 28, 28)
    out = model(x)
    assert tuple(out.shape) == (4, 9)
    assert count_parameters(model) > 1000


def test_calibration_and_ece() -> None:
    rng = np.random.default_rng(0)
    # Construct deliberately overconfident logits.
    labels = rng.integers(0, 9, size=200)
    logits = rng.normal(0, 1.0, size=(200, 9)).astype(np.float32)
    for i, lbl in enumerate(labels):
        if i % 4 != 0:
            logits[i, lbl] += 6.0
        else:
            logits[i, (lbl + 1) % 9] += 5.0
    cal = fit_temperature(logits, labels, n_bins=10)
    assert 0.05 <= cal["temperature"] <= 10.0
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    ece, bins = expected_calibration_error(probs, labels, n_bins=10)
    assert 0.0 <= ece <= 1.0
    assert len(bins) == 10


def test_gradcam_and_onnx_parity(tmp_path: Path) -> None:
    model = build_model("cnn", num_classes=9).eval()
    cam = GradCAM(model)
    inp = torch.rand(1, 1, 28, 28)
    heat = cam.generate(inp, target_class=3)
    assert heat.shape == (28, 28)
    assert float(np.min(heat)) >= 0.0 and float(np.max(heat)) <= 1.0001

    onnx_path = tmp_path / "test_cnn.onnx"
    export_to_onnx(model, onnx_path)
    assert onnx_path.is_file()
    samples = np.random.rand(8, 1, 28, 28).astype(np.float32)
    parity = verify_onnx_parity(model, onnx_path, samples, atol=1e-4)
    assert parity["passed"], parity

    pt_path = tmp_path / "test_cnn.pt"
    torch.save({"model_name": "cnn", "state_dict": model.state_dict(), "dropout": 0.25}, pt_path)
    temp_path = tmp_path / "temp.json"
    save_temperature(temp_path, {"temperature": 1.25})

    clf = TileClassifier(model_path=pt_path, onnx_path=onnx_path, temperature_path=temp_path, prefer_onnx=True)
    assert clf.is_ready
    assert clf.backend == "onnxruntime"
    preds = clf.predict_batch((samples[:, 0] * 255).astype(np.uint8), include_gradcam=True)
    assert len(preds) == 8
    assert len(preds[0].top3) == 3
    assert preds[0].gradcam_b64
