"""Score the finished detector on the 500 test pairs.

    python -m boardsight.evaluate --data data/PCBData

Uses the exported model and the same code path as the web app, so the numbers and the time
describe what a user really gets. Nothing is tuned here.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .data import Pair, read_split
from .detector import Detector
from .regions import find_regions, overlap, prepare
from .scoring import MATCH, score


def candidates_alone(pairs: list[Pair]) -> dict:
    """How far step 1 gets without the network."""
    found = total = extra = 0
    for pair in pairs:
        board, reference, _ = prepare(pair.board, pair.reference)
        boxes = find_regions(board, reference)
        total += len(pair.truth)
        found += sum(any(overlap(b, t[:4]) > MATCH for b in boxes) for t in pair.truth)
        extra += sum(all(overlap(b, t[:4]) <= MATCH for t in pair.truth) for b in boxes)
    return {"defects_located": found / total, "false_candidates_per_image": extra / len(pairs)}


def evaluate(data: str, model: str, training: str, out: str) -> dict:
    threshold = json.loads(Path(training).read_text())["threshold"]
    detector = Detector(model)
    known = {pair.split("/")[0] for pair in (Path(data) / "trainval.txt").read_text().split()}
    pairs = read_split(data, "test")

    results, seconds = [], []
    for pair in pairs:
        started = time.perf_counter()
        found, _ = detector.inspect(pair.board, pair.reference, threshold=0)
        seconds.append(time.perf_counter() - started)
        results.append(([(d.box, d.kind, d.confidence) for d in found], pair.truth))

    def part(keep) -> dict:
        return score([r for r, p in zip(results, pairs, strict=True) if keep(p)], threshold)

    report = {
        "threshold": threshold,
        "all": part(lambda p: True),
        "stricter_overlap_0.5": score(results, threshold, 0.5),
        "board_designs_seen_in_training": part(lambda p: p.group in known),
        "board_designs_never_seen": part(lambda p: p.group not in known),
        "opencv_step_alone": candidates_alone(pairs),
        "milliseconds_per_image": float(np.median(seconds) * 1000),
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/PCBData")
    parser.add_argument("--model", default="models/defectnet.onnx")
    parser.add_argument("--training", default="models/training.json")
    parser.add_argument("--out", default="reports/test.json")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.data, args.model, args.training, args.out), indent=2))
