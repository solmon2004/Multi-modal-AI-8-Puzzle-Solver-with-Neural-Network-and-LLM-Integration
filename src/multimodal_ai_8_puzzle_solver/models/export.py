"""ONNX export and PyTorch-vs-ONNX numeric parity verification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


def export_to_onnx(model: nn.Module, output_path: Path, opset: int = 17) -> Path:
    """Export a 28x28 grayscale tile classifier with dynamic batch dimension."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    dummy = torch.zeros(1, 1, 28, 28, dtype=torch.float32)

    export_kwargs: dict[str, Any] = {
        "input_names": ["input"],
        "output_names": ["logits"],
        "dynamic_axes": {"input": {0: "batch"}, "logits": {0: "batch"}},
        "opset_version": opset,
    }
    try:
        torch.onnx.export(model_cpu, (dummy,), str(output_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model_cpu, (dummy,), str(output_path), **export_kwargs)
    return output_path


def verify_onnx_parity(
    model: nn.Module,
    onnx_path: Path,
    samples: np.ndarray,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Verify ONNX Runtime outputs match PyTorch logits within `atol`."""
    import onnxruntime as ort

    model_cpu = model.to("cpu").eval()
    inp = samples.astype(np.float32)
    with torch.no_grad():
        pt_logits = model_cpu(torch.from_numpy(inp)).numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_logits = session.run(["logits"], {"input": inp})[0]
    max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    mean_diff = float(np.mean(np.abs(pt_logits - ort_logits)))
    return {
        "passed": max_diff <= atol,
        "atol": atol,
        "max_abs_diff": round(max_diff, 8),
        "mean_abs_diff": round(mean_diff, 8),
    }
