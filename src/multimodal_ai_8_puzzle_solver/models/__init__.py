"""PyTorch architectures, calibration, Grad-CAM explainability, and ONNX export."""

from .architectures import CompactResNet, MLPBaseline, PuzzleCNN, build_model, count_parameters
from .calibration import (
    TemperatureScaler,
    expected_calibration_error,
    fit_temperature,
    load_temperature,
    plot_confusion_matrix,
    plot_reliability_diagram,
    save_temperature,
)
from .export import export_to_onnx, verify_onnx_parity
from .gradcam import GradCAM, overlay_heatmap_b64
from .inference import TileClassifier, TilePrediction

__all__ = [
    "CompactResNet",
    "GradCAM",
    "MLPBaseline",
    "PuzzleCNN",
    "TemperatureScaler",
    "TileClassifier",
    "TilePrediction",
    "build_model",
    "count_parameters",
    "expected_calibration_error",
    "export_to_onnx",
    "fit_temperature",
    "load_temperature",
    "overlay_heatmap_b64",
    "plot_confusion_matrix",
    "plot_reliability_diagram",
    "save_temperature",
    "verify_onnx_parity",
]
