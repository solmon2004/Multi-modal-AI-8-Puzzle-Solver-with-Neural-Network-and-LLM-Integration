"""Post-hoc temperature scaling, ECE measurement, and diagnostic plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


class TemperatureScaler(nn.Module):
    """Single-parameter post-hoc calibration scaler dividing logits by T > 0."""

    def __init__(self, initial_temperature: float = 1.0) -> None:
        super().__init__()
        self.log_temperature = nn.Parameter(
            torch.tensor(float(np.log(max(0.05, initial_temperature))), dtype=torch.float32)
        )

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temperature).clamp(0.05, 10.0).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = torch.exp(self.log_temperature).clamp(0.05, 10.0)
        return logits / temp


def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error (ECE) and per-bin reliability statistics."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    correct = (predictions == labels).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = max(1, len(labels))
    ece = 0.0
    bins: list[dict[str, float]] = []

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(mask))
        if count == 0:
            bins.append({"bin_mid": float((lo + hi) / 2.0), "accuracy": 0.0, "confidence": 0.0, "count": 0.0})
            continue
        acc = float(np.mean(correct[mask]))
        conf = float(np.mean(confidences[mask]))
        ece += (count / total) * abs(acc - conf)
        bins.append({"bin_mid": float((lo + hi) / 2.0), "accuracy": acc, "confidence": conf, "count": float(count)})

    return float(ece), bins


def fit_temperature(logits: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> dict[str, Any]:
    """Optimize scalar temperature T via L-BFGS minimizing NLL on validation logits."""
    logits_t = torch.from_numpy(logits.astype(np.float32))
    labels_t = torch.from_numpy(labels.astype(np.int64))
    criterion = nn.CrossEntropyLoss()

    raw_probs = torch.softmax(logits_t, dim=1).numpy()
    ece_before, bins_before = expected_calibration_error(raw_probs, labels, n_bins=n_bins)
    nll_before = float(criterion(logits_t, labels_t).item())

    scaler = TemperatureScaler(1.0)
    optimizer = torch.optim.LBFGS([scaler.log_temperature], lr=0.1, max_iter=60)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = criterion(scaler(logits_t), labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        scaled_logits = scaler(logits_t)
        nll_after = float(criterion(scaled_logits, labels_t).item())
        cal_probs = torch.softmax(scaled_logits, dim=1).numpy()
    ece_after, bins_after = expected_calibration_error(cal_probs, labels, n_bins=n_bins)

    return {
        "temperature": round(scaler.temperature, 6),
        "nll_before": round(nll_before, 6),
        "nll_after": round(nll_after, 6),
        "ece_before": round(ece_before, 6),
        "ece_after": round(ece_after, 6),
        "bins_before": bins_before,
        "bins_after": bins_after,
    }


def save_temperature(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_temperature(path: Path) -> float:
    if not path.is_file():
        return 1.0
    data = json.loads(path.read_text(encoding="utf-8"))
    return float(max(0.05, min(10.0, data.get("temperature", 1.0))))


def plot_reliability_diagram(calibration: dict[str, Any], output_path: Path, title: str = "Calibration Reliability Diagram") -> Path:
    """Save before vs. after temperature-scaling reliability diagram."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    fig.patch.set_facecolor("#0f172a")
    for ax, key, ece_key, label in (
        (axes[0], "bins_before", "ece_before", "Before Calibration"),
        (axes[1], "bins_after", "ece_after", f"After Temp Scaling (T={calibration['temperature']:.3f})"),
    ):
        ax.set_facecolor("#1e293b")
        bins = [b for b in calibration[key] if b["count"] > 0]
        confs = [b["confidence"] for b in bins]
        accs = [b["accuracy"] for b in bins]
        ax.plot([0, 1], [0, 1], "--", color="#94a3b8", linewidth=1.2, label="Perfect")
        ax.bar(confs, accs, width=0.055, color="#38bdf8", alpha=0.82, edgecolor="#0ea5e9", label="Empirical")
        ax.set_title(f"{label}\nECE = {calibration[ece_key]:.4f}", color="#f8fafc", fontsize=10)
        ax.set_xlabel("Predicted Confidence", color="#cbd5e1")
        ax.tick_params(colors="#cbd5e1")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(color="#334155", alpha=0.5, linewidth=0.6)
        ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)
    axes[0].set_ylabel("Empirical Accuracy", color="#cbd5e1")
    plt.suptitle(title, color="#f8fafc", fontsize=12)
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def plot_confusion_matrix(
    cm: np.ndarray,
    output_path: Path,
    title: str = "Confusion Matrix (0=blank, 1-8)",
) -> Path:
    """Save normalized confusion matrix heatmap."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    norm_cm = cm / row_sums
    labels = ["0 (B)"] + [str(d) for d in range(1, 9)]

    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    im = ax.imshow(norm_cm, cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#cbd5e1")

    ax.set_xticks(range(9), labels=labels, color="#cbd5e1")
    ax.set_yticks(range(9), labels=labels, color="#cbd5e1")
    ax.set_xlabel("Predicted Class", color="#f8fafc")
    ax.set_ylabel("True Class", color="#f8fafc")
    ax.set_title(title, color="#f8fafc", fontsize=11, pad=10)

    for r in range(9):
        for c in range(9):
            val = norm_cm[r, c]
            txt_color = "#0f172a" if val > 0.55 else "#e2e8f0"
            ax.text(c, r, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=7.5)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path
