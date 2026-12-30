"""Precision, recall, F1 and average precision, by DeepPCB's own rule.

A prediction is right when it names the correct defect and its box overlaps the labelled
box by more than 0.33. Each labelled defect can be matched once, so a second box on the
same defect counts as a false alarm.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .classes import CLASSES
from .regions import overlap

MATCH = 0.33


def match(predictions, truth, limit: float = MATCH) -> list[bool]:
    """predictions: (box, class, confidence), any order. Returns right or wrong for each."""
    used: set[int] = set()
    right = [False] * len(predictions)
    for i in sorted(range(len(predictions)), key=lambda i: -predictions[i][2]):
        box, kind, _ = predictions[i]
        best, best_overlap = None, limit
        for j, row in enumerate(truth):
            if j in used or row[4] != kind:
                continue
            shared = overlap(box, row[:4])
            if shared > best_overlap:
                best, best_overlap = j, shared
        if best is not None:
            used.add(best)
            right[i] = True
    return right


def _average_precision(confidence, right, total: int) -> float:
    if total == 0 or len(right) == 0:
        return 0.0
    order = np.argsort(-np.asarray(confidence), kind="stable")
    hits = np.cumsum(np.asarray(right)[order])
    precision = hits / np.arange(1, len(hits) + 1)
    recall = hits / total
    # Precision may only fall as recall rises, the usual way to smooth the curve.
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(np.concatenate([[0.0], recall])) * precision))


def score(results, threshold: float, limit: float = MATCH) -> dict:
    """results: one (predictions, truth) per image, predictions at every confidence."""
    rows = defaultdict(list)
    totals = defaultdict(int)
    for predictions, truth in results:
        for (_, kind, confidence), ok in zip(
            predictions, match(predictions, truth, limit), strict=True
        ):
            rows[kind].append((confidence, ok))
        for row in truth:
            totals[row[4]] += 1

    out: dict = {"per_class": {}}
    all_hits = all_kept = 0
    for kind in range(1, len(CLASSES)):
        confidence = [c for c, _ in rows[kind]]
        right = [ok for _, ok in rows[kind]]
        kept = [ok for c, ok in rows[kind] if c >= threshold]
        hits = sum(kept)
        all_hits += hits
        all_kept += len(kept)
        precision = hits / len(kept) if kept else 0.0
        recall = hits / totals[kind] if totals[kind] else 0.0
        out["per_class"][CLASSES[kind]] = {
            "defects": totals[kind],
            "precision": precision,
            "recall": recall,
            "average_precision": _average_precision(confidence, right, totals[kind]),
        }
    total = sum(totals.values())
    precision = all_hits / all_kept if all_kept else 0.0
    recall = all_hits / total if total else 0.0
    out |= {
        "images": len(results),
        "defects": total,
        "found": all_hits,
        "missed": total - all_hits,
        "false_alarms": all_kept - all_hits,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "mean_average_precision": float(
            np.mean([c["average_precision"] for c in out["per_class"].values()])
        ),
    }
    return out
