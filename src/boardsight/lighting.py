"""Measure how poor light affects the detector, with and without light correction.

    python -m boardsight.lighting --split validation
    python -m boardsight.lighting --split test

The board image is darkened by the computer, and the reference is left alone, because a
reference would be a clean picture taken once. "before" uses a fixed cut between black and
white at 127. "after" is what the app does. The network is the same in both.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from .data import Pair, hold_out, read_split
from .detector import Detector
from .regions import line_up, to_black_and_white
from .scoring import score


def dim(image: np.ndarray, level: float) -> np.ndarray:
    """The whole image at a fraction of its brightness."""
    return (image * level).astype(np.uint8)


def uneven(image: np.ndarray, darkest: float) -> np.ndarray:
    """Full light at the left edge, fading to `darkest` at the right edge."""
    fade = np.linspace(1, darkest, image.shape[1])  # one value per column
    return (image * fade).astype(np.uint8)


LIGHTS = {
    "full light": lambda image: image,
    "60% light": lambda image: dim(image, 0.6),
    "40% light": lambda image: dim(image, 0.4),
    "20% light": lambda image: dim(image, 0.2),
    "right edge at 30%": lambda image: uneven(image, 0.3),
    "right edge at 10%": lambda image: uneven(image, 0.1),
}


def inspect_with_fixed_cut(detector: Detector, board: np.ndarray, reference: np.ndarray):
    board, reference = to_black_and_white(board), to_black_and_white(reference)
    reference, _ = line_up(board, reference)
    return detector.inspect_pair(board, reference)


def inspect_with_correction(detector: Detector, board: np.ndarray, reference: np.ndarray):
    return detector.inspect(board, reference, threshold=0)[0]


def measure(detector: Detector, pairs: list[Pair], light, inspect, threshold: float) -> dict:
    results = []
    for pair in pairs:
        found = inspect(detector, light(pair.board), pair.reference)
        results.append(([(d.box, d.kind, d.confidence) for d in found], pair.truth))
    full = score(results, threshold)
    return {k: full[k] for k in ("precision", "recall", "f1", "missed", "false_alarms")}


def compare(data: str, split: str, model: str, training: str, out: str) -> dict:
    threshold = json.loads(Path(training).read_text())["threshold"]
    detector = Detector(model)
    if split == "test":
        pairs = read_split(data, "test")
    else:  # the same 150 pairs that training held back
        pairs, _ = hold_out(read_split(data, "trainval"), random.Random(0))

    report: dict = {"split": split, "images": len(pairs), "threshold": threshold, "lights": {}}
    print(f"{len(pairs)} {split} pairs{'F1 before':>16}{'F1 after':>12}")
    for name, light in LIGHTS.items():
        before = measure(detector, pairs, light, inspect_with_fixed_cut, threshold)
        after = measure(detector, pairs, light, inspect_with_correction, threshold)
        report["lights"][name] = {"before": before, "after": after}
        print(f"{name:22}{before['f1']:>12.3f}{after['f1']:>12.3f}", flush=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / f"lighting_{split}.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/PCBData")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--model", default="models/defectnet.onnx")
    parser.add_argument("--training", default="models/training.json")
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()
    compare(args.data, args.split, args.model, args.training, args.out)
