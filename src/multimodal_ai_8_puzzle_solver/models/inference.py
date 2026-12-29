"""Unified calibrated PyTorch / ONNX tile classifier with optional Grad-CAM."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .architectures import build_model, count_parameters
from .calibration import load_temperature
from .gradcam import GradCAM, overlay_heatmap_b64


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


@dataclass
class TilePrediction:
    predicted_class: int
    confidence: float
    probs: list[float]
    top3: list[dict[str, float | int]]
    gradcam_b64: str | None = None


class TileClassifier:
    """Runs calibrated digit/blank inference using ONNX Runtime or PyTorch."""

    def __init__(
        self,
        model_path: Path | None = None,
        onnx_path: Path | None = None,
        temperature_path: Path | None = None,
        prefer_onnx: bool = True,
        device: str = "cpu",
    ) -> None:
        self.device = device
        self.temperature = load_temperature(temperature_path) if temperature_path else 1.0
        self.model_name = "unloaded"
        self.backend = "none"
        self.num_params = 0
        self.dataset_name = "unknown"
        self._pt_model: nn.Module | None = None
        self._ort_session: Any = None
        self._gradcam: GradCAM | None = None
        self.calibration_info: dict[str, Any] = {}

        if temperature_path and temperature_path.is_file():
            try:
                self.calibration_info = json.loads(temperature_path.read_text(encoding="utf-8"))
            except Exception:
                self.calibration_info = {}

        if model_path and model_path.is_file():
            ckpt = torch.load(model_path, map_location=device, weights_only=False)
            if isinstance(ckpt, dict) and "state_dict" in ckpt:
                self.model_name = str(ckpt.get("model_name", "cnn"))
                self.dataset_name = str(ckpt.get("dataset_name", "unknown"))
                dropout = float(ckpt.get("dropout", 0.25))
                model = build_model(self.model_name, num_classes=9, dropout=dropout)
                model.load_state_dict(ckpt["state_dict"])
                model.to(device).eval()
                self._pt_model = model
                self.num_params = count_parameters(model)
                if getattr(model, "gradcam_layer", None) is not None:
                    self._gradcam = GradCAM(model)
                self.backend = "pytorch"

        if prefer_onnx and onnx_path and onnx_path.is_file():
            try:
                import onnxruntime as ort

                self._ort_session = ort.InferenceSession(
                    str(onnx_path), providers=["CPUExecutionProvider"]
                )
                self.backend = "onnxruntime"
                if self.model_name == "unloaded":
                    self.model_name = onnx_path.stem
            except Exception:
                self._ort_session = None

    @property
    def is_ready(self) -> bool:
        return self._ort_session is not None or self._pt_model is not None

    def predict_logits(self, batch_tiles: np.ndarray) -> np.ndarray:
        """Accept uint8 or float32 array `(N, 28, 28)` and return raw logits `(N, 9)`."""
        arr = batch_tiles.astype(np.float32)
        if arr.size and float(np.max(arr)) > 1.5:
            arr = arr / 255.0
        if arr.ndim == 3:
            arr = arr[:, None, :, :]

        if self._ort_session is not None:
            return np.asarray(self._ort_session.run(["logits"], {"input": arr})[0], dtype=np.float32)
        if self._pt_model is not None:
            with torch.no_grad():
                tensor = torch.from_numpy(arr).to(self.device)
                return self._pt_model(tensor).cpu().numpy().astype(np.float32)
        raise RuntimeError(
            "No trained classifier loaded. Run scripts/train.py or Colab training notebook and place weights under models/."
        )

    def predict_batch(
        self,
        tiles_u8: np.ndarray,
        include_gradcam: bool = False,
    ) -> list[TilePrediction]:
        """Classify a batch of 28x28 uint8 tiles with calibrated probabilities."""
        logits = self.predict_logits(tiles_u8)
        scaled = logits / max(0.05, self.temperature)
        probs = _softmax(scaled)

        results: list[TilePrediction] = []
        for idx in range(len(tiles_u8)):
            p = probs[idx]
            pred_cls = int(np.argmax(p))
            top_indices = np.argsort(p)[::-1][:3]
            top3 = [{"digit": int(k), "prob": round(float(p[k]), 4)} for k in top_indices]
            cam_b64: str | None = None
            if include_gradcam and self._gradcam is not None and self._pt_model is not None:
                inp = torch.from_numpy(tiles_u8[idx].astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(self.device)
                heatmap = self._gradcam.generate(inp, target_class=pred_cls)
                cam_b64 = overlay_heatmap_b64(tiles_u8[idx], heatmap)
            results.append(
                TilePrediction(
                    predicted_class=pred_cls,
                    confidence=float(p[pred_cls]),
                    probs=[float(v) for v in p],
                    top3=top3,
                    gradcam_b64=cam_b64,
                )
            )
        return results

    def status_dict(self) -> dict[str, Any]:
        return {
            "ready": self.is_ready,
            "backend": self.backend,
            "model_name": self.model_name,
            "dataset_name": self.dataset_name,
            "num_params": self.num_params,
            "temperature": round(self.temperature, 4),
            "ece_before": self.calibration_info.get("ece_before"),
            "ece_after": self.calibration_info.get("ece_after"),
            "gradcam_supported": self._gradcam is not None,
        }
