"""Both steps together, using ONNX Runtime so the app doesn't need PyTorch installed."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .classes import CLASSES
from .crops import cut, target_to_box
from .regions import find_regions, overlap, prepare

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "defectnet.onnx"


@dataclass
class Defect:
    box: tuple[float, float, float, float]
    kind: int
    confidence: float

    @property
    def name(self) -> str:
        return CLASSES[self.kind]


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def keep_best(defects: list[Defect], limit: float = 0.3) -> list[Defect]:
    """Several candidates can land on one defect. Keep only the most confident."""
    kept: list[Defect] = []
    for d in sorted(defects, key=lambda d: -d.confidence):
        if all(overlap(d.box, k.box) < limit for k in kept):
            kept.append(d)
    return kept


def decode(boxes, scores: np.ndarray, targets: np.ndarray, shape) -> list[Defect]:
    """Turn raw network output into defects."""
    height, width = shape
    found = []
    for box, p, t in zip(boxes, softmax(scores), targets, strict=True):
        kind = int(p[1:].argmax()) + 1
        found.append(Defect(target_to_box(box, t, width, height), kind, float(p[kind])))
    return keep_best(found)


class Detector:
    def __init__(self, model: str | Path = DEFAULT_MODEL) -> None:
        import onnxruntime

        self.session = onnxruntime.InferenceSession(str(model), providers=["CPUExecutionProvider"])

    def inspect_pair(self, board: np.ndarray, reference: np.ndarray) -> list[Defect]:
        """board and reference must already have been through prepare()."""
        boxes = find_regions(board, reference)
        if not boxes:
            return []
        crops = np.stack([cut(board, reference, b) for b in boxes]).astype(np.float32) / 255
        scores, targets = self.session.run(None, {"crops": crops})
        return decode(boxes, scores, targets, board.shape)

    def inspect(
        self, board: np.ndarray, reference: np.ndarray, threshold: float
    ) -> tuple[list[Defect], tuple[int, int]]:
        """Raw images in, defects out. Also says how far the reference had to be moved."""
        if board.shape[:2] != reference.shape[:2]:
            raise ValueError("The board and the reference must be the same size.")
        board, reference, shift = prepare(board, reference)
        found = self.inspect_pair(board, reference)
        return [d for d in found if d.confidence >= threshold], shift
