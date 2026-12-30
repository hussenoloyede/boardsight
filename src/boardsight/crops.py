"""Cut the picture the network sees around each candidate box."""

from __future__ import annotations

import cv2
import numpy as np

SIZE = 64  # pixels, both ways


def window(box) -> tuple[float, float, float]:
    """Centre and side of a square around the box, wide enough to show its surroundings.

    A spur and a short can look alike close up. What tells them apart is whether the copper
    reaches the next track, so the network needs to see the neighbourhood.
    """
    side = max(64.0, 1.4 * max(box[2] - box[0], box[3] - box[1]))
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, side


def cut(board: np.ndarray, reference: np.ndarray, box) -> np.ndarray:
    """Three layers, like the red, green and blue of a photo: board, reference, difference."""
    cx, cy, side = window(box)
    scale = SIZE / side
    move = np.float32([[scale, 0, SIZE / 2 - cx * scale], [0, scale, SIZE / 2 - cy * scale]])

    def take(image: np.ndarray) -> np.ndarray:
        return cv2.warpAffine(
            image, move, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    return np.stack([take(board), take(reference), take(cv2.absdiff(board, reference))])


def box_to_target(box, truth) -> list[float]:
    """What the network must learn to correct: how far off the candidate box is."""
    cx, cy, side = window(box)
    return [
        ((truth[0] + truth[2]) / 2 - cx) / side,
        ((truth[1] + truth[3]) / 2 - cy) / side,
        (truth[2] - truth[0]) / side,
        (truth[3] - truth[1]) / side,
    ]


def target_to_box(box, target, width: int, height: int) -> tuple[float, float, float, float]:
    """The reverse of box_to_target, kept inside the image."""
    cx, cy, side = window(box)
    x, y = cx + float(target[0]) * side, cy + float(target[1]) * side
    w, h = max(float(target[2]) * side, 4.0), max(float(target[3]) * side, 4.0)
    return (max(x - w / 2, 0.0), max(y - h / 2, 0.0), min(x + w / 2, float(width)), min(y + h / 2, float(height)))  # fmt: skip
