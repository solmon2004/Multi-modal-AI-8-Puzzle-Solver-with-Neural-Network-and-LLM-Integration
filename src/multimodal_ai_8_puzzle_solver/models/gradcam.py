"""Grad-CAM visual attribution for PuzzleCNN and CompactResNet."""

from __future__ import annotations

import base64

import cv2
import numpy as np
import torch
import torch.nn as nn


class GradCAM:
    """Compute class-discriminative Grad-CAM heatmaps for a convolutional layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model
        self.target_layer = target_layer or getattr(model, "gradcam_layer", None)
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []

    def _register(self) -> None:
        if self.target_layer is None:
            return

        def fwd_hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            self._activations = output.detach()

        def bwd_hook(
            _module: nn.Module,
            _grad_input: tuple[torch.Tensor, ...] | torch.Tensor,
            grad_output: tuple[torch.Tensor, ...] | torch.Tensor,
        ) -> None:
            out_t = grad_output[0] if isinstance(grad_output, tuple) else grad_output
            if out_t is not None:
                self._gradients = out_t.detach()

        self._hooks = [
            self.target_layer.register_forward_hook(fwd_hook),
            self.target_layer.register_full_backward_hook(bwd_hook),
        ]

    def _clear(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks = []
        self._activations = None
        self._gradients = None

    def generate(self, input_tensor: torch.Tensor, target_class: int | None = None) -> np.ndarray:
        """Return a normalized (H, W) float32 heatmap in [0, 1] for a single (1, 1, H, W) input."""
        if self.target_layer is None:
            return np.zeros((input_tensor.shape[-2], input_tensor.shape[-1]), dtype=np.float32)

        was_training = self.model.training
        self.model.eval()
        self._register()
        try:
            inp = input_tensor.clone().detach().requires_grad_(True)
            self.model.zero_grad(set_to_none=True)
            logits = self.model(inp)
            cls = int(torch.argmax(logits, dim=1).item()) if target_class is None else int(target_class)
            score = logits[0, cls]
            score.backward()

            if self._activations is None or self._gradients is None:
                return np.zeros((inp.shape[-2], inp.shape[-1]), dtype=np.float32)

            weights = self._gradients.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * self._activations).sum(dim=1, keepdim=False))[0]
            cam_np = cam.cpu().numpy().astype(np.float32)
            max_val = float(np.max(cam_np))
            if max_val > 1e-8:
                cam_np /= max_val
            return cv2.resize(cam_np, (inp.shape[-1], inp.shape[-2]), interpolation=cv2.INTER_LINEAR)
        finally:
            self._clear()
            if was_training:
                self.model.train()


def overlay_heatmap_b64(tile_gray: np.ndarray, heatmap: np.ndarray, out_size: int = 84, alpha: float = 0.45) -> str:
    """Blend a grayscale 28x28 tile with a TURBO Grad-CAM heatmap and encode as base64 PNG."""
    gray_big = cv2.resize(tile_gray.astype(np.uint8), (out_size, out_size), interpolation=cv2.INTER_NEAREST)
    cam_big = cv2.resize(np.clip(heatmap, 0.0, 1.0), (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    cam_u8 = (cam_big * 255).astype(np.uint8)
    color_cam = cv2.applyColorMap(cam_u8, cv2.COLORMAP_TURBO)
    gray_bgr = cv2.cvtColor(gray_big, cv2.COLOR_GRAY2BGR)
    blended = cv2.addWeighted(gray_bgr, 1.0 - alpha, color_cam, alpha, 0.0)
    ok, buf = cv2.imencode(".png", blended)
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")
