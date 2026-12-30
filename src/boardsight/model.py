"""The network: four convolution blocks, then two answers from the same features."""

from __future__ import annotations

import torch
from torch import nn

from .classes import CLASSES


def block(inputs: int, outputs: int) -> nn.Sequential:
    """Look for patterns, keep the strongest, halve the picture."""
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class DefectNet(nn.Module):
    """Input: 3 x 64 x 64. Outputs: a score per class, and a corrected box."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(block(3, 24), block(24, 48), block(48, 96), block(96, 128))
        self.shared = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 4 * 4, 128), nn.ReLU(inplace=True), nn.Dropout(0.3)
        )
        self.what = nn.Linear(128, len(CLASSES))
        self.where = nn.Linear(128, 4)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shared = self.shared(self.features(x))
        return self.what(shared), self.where(shared)
