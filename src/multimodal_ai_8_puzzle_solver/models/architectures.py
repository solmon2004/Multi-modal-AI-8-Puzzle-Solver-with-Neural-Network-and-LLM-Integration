"""Digit and blank-tile classification architectures (9 classes: 0=blank, 1..8)."""

from __future__ import annotations

import torch
import torch.nn as nn


class MLPBaseline(nn.Module):
    """Non-spatial baseline establishing the lower bound vs. convolutional models."""

    def __init__(self, num_classes: int = 9, hidden_dim: int = 256, dropout: float = 0.25) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )
        self.gradcam_layer: nn.Module | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PuzzleCNN(nn.Module):
    """Compact custom CNN optimized for multi-domain 8-puzzle digit recognition."""

    def __init__(self, num_classes: int = 9, dropout: float = 0.25) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14x14
            nn.Dropout2d(dropout * 0.5),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 7x7
            nn.Dropout2d(dropout * 0.7),
        )
        self.last_conv = nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False)
        self.block3_tail = nn.Sequential(
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, num_classes),
        )
        self.gradcam_layer: nn.Module | None = self.last_conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.last_conv(x)
        x = self.block3_tail(x)
        return self.classifier(x)


class _ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)


class CompactResNet(nn.Module):
    """Lightweight residual CNN for 28x28 grayscale puzzle tiles."""

    def __init__(self, num_classes: int = 9, dropout: float = 0.25) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stage1 = _ResidualBlock(32, 32, stride=1)
        self.stage2 = _ResidualBlock(32, 64, stride=2)   # 14x14
        self.stage3 = _ResidualBlock(64, 128, stride=2)  # 7x7
        self.stage4 = _ResidualBlock(128, 128, stride=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )
        self.gradcam_layer: nn.Module | None = self.stage4.conv2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x)
        return self.head(x)


def build_model(name: str, num_classes: int = 9, dropout: float = 0.25) -> nn.Module:
    """Instantiate a registered model architecture by short name."""
    key = name.strip().lower()
    if key == "mlp":
        return MLPBaseline(num_classes=num_classes, dropout=dropout)
    if key == "cnn":
        return PuzzleCNN(num_classes=num_classes, dropout=dropout)
    if key == "resnet":
        return CompactResNet(num_classes=num_classes, dropout=dropout)
    raise ValueError(f"Unknown model {name!r}; expected one of 'mlp', 'cnn', 'resnet'.")


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
