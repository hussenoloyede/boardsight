"""Read DeepPCB: pairs of images plus a text file of labelled boxes."""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from .regions import prepare

VALIDATION_PAIRS = 150


@dataclass
class Pair:
    name: str
    group: str  # which physical board design the crop came from
    board: np.ndarray
    reference: np.ndarray
    truth: list[tuple[int, int, int, int, int]]  # left, top, right, bottom, class


def read_labels(path: Path) -> list[tuple[int, int, int, int, int]]:
    return [tuple(map(int, line.split())) for line in path.read_text().splitlines() if line.strip()]


def read_split(root: str | Path, split: str) -> list[Pair]:
    """The images as they are on disk, in shades of grey.

    split is "trainval" (1,000 pairs) or "test" (500 pairs), as the authors divided them.
    """
    root = Path(root)
    listing = root / f"{split}.txt"
    if not listing.exists():
        raise FileNotFoundError(f"{listing} not found. Run: python -m boardsight.download")

    pairs = []
    for line in listing.read_text().splitlines():
        if not line.strip():
            continue
        image, labels = line.split()
        stem = root / image.removesuffix(".jpg")
        board = cv2.imread(f"{stem}_test.jpg", cv2.IMREAD_GRAYSCALE)
        reference = cv2.imread(f"{stem}_temp.jpg", cv2.IMREAD_GRAYSCALE)
        if board is None or reference is None:
            raise FileNotFoundError(f"Missing image pair for {stem}")
        pairs.append(
            Pair(stem.name, image.split("/")[0], board, reference, read_labels(root / labels))
        )
    return pairs


def load_split(root: str | Path, split: str) -> list[Pair]:
    """The same pairs, made black and white and lined up."""
    ready = []
    for pair in read_split(root, split):
        board, reference, _ = prepare(pair.board, pair.reference)
        ready.append(replace(pair, board=board, reference=reference))
    return ready


def hold_out(pairs: list[Pair], rng: random.Random) -> tuple[list[Pair], list[Pair]]:
    """Shuffle, then split into (validation, training)."""
    rng.shuffle(pairs)
    return pairs[:VALIDATION_PAIRS], pairs[VALIDATION_PAIRS:]
