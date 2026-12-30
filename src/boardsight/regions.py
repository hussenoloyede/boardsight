"""Step 1, plain OpenCV: find every place where a board differs from its reference.

There is no learning here. Dim or uneven light is evened out, the board and a defect-free
reference are lined up and compared, and each patch that differs becomes a candidate for
the network to look at.
"""

from __future__ import annotations

import cv2
import numpy as np

# How many pixels an edge may move before it counts as a difference. A small number
# catches thin spurs but also rough edges; a large one ignores rough edges but misses
# thin defects. All three are tried and the network throws away the false ones.
TOLERANCES = (1, 2, 3)
MAX_SHIFT = 4
MIN_AREA = 6
LIGHT_GRID = 64  # the light is estimated on a small 64 x 64 copy of the image
LIGHT_BLUR = 6  # how smooth the light is, in squares of that grid

Box = tuple[int, int, int, int]  # left, top, right, bottom


def to_black_and_white(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)[1]


def light_on(board: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """How brightly each part of the board is lit: 255 is full light, 0 is darkness.

    The reference says where there is no copper, and bare board should be white. So however
    grey the photo is in those places, that is the light. In between, it is filled in from
    the nearest bare places. `reference` must already be black and white.
    """
    # Stay a few pixels away from the copper, because the two images aren't lined up yet.
    margin = np.ones((2 * MAX_SHIFT + 1, 2 * MAX_SHIFT + 1), np.uint8)
    bare = cv2.erode(reference, margin).astype(np.float32) / 255
    if not bare.any():
        return np.full(board.shape, 255, np.float32)

    def smooth(image: np.ndarray) -> np.ndarray:
        small = cv2.resize(image, (LIGHT_GRID, LIGHT_GRID), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(small, (0, 0), LIGHT_BLUR)

    seen, weight = smooth(board * bare), smooth(bare)
    everywhere = float((board * bare).sum() / bare.sum())
    # Deep inside a large copper area there is nothing to go by, so use the average there.
    light = np.where(weight > 0.01, seen / np.maximum(weight, 0.01), everywhere)
    height, width = board.shape
    return cv2.resize(light.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)


def prepare(
    board: np.ndarray, reference: np.ndarray
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Two raw images in, two black and white images that line up out, and how far one moved.

    A board pixel counts as white when it is at least half as bright as the light falling on
    it. In full light that is the usual cut at 127, and in dim light the cut moves down.
    """
    reference = to_black_and_white(reference)
    if board.ndim == 3:
        board = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
    board = np.where(board > light_on(board, reference) / 2, 255, 0).astype(np.uint8)
    reference, shift = line_up(board, reference)
    return board, reference, shift


def line_up(board: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """Slide the reference a few pixels each way and keep the position that fits best."""
    height, width = board.shape
    m = MAX_SHIFT
    middle = board[m:-m, m:-m]

    def mismatch(shift: tuple[int, int]) -> tuple[int, int]:
        dx, dy = shift
        window = reference[m + dy : height - m + dy, m + dx : width - m + dx]
        # Ties go to the smallest move, so an identical pair stays where it is.
        return cv2.countNonZero(cv2.bitwise_xor(middle, window)), abs(dx) + abs(dy)

    shifts = [(dx, dy) for dy in range(-m, m + 1) for dx in range(-m, m + 1)]
    dx, dy = min(shifts, key=mismatch)
    if (dx, dy) == (0, 0):
        return reference, (0, 0)
    move = np.float32([[1, 0, -dx], [0, 1, -dy]])
    moved = cv2.warpAffine(
        reference, move, (width, height), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE
    )
    return moved, (dx, dy)


def differences(board: np.ndarray, reference: np.ndarray, tolerance: int) -> np.ndarray:
    """White where the board has copper it shouldn't, or lacks copper it should have.

    Copper is black. Growing the reference by `tolerance` pixels before comparing means an
    edge that moved by that much or less is not reported.
    """
    size = 2 * tolerance + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    extra_copper = cv2.bitwise_and(cv2.bitwise_not(board), cv2.erode(reference, kernel))
    lost_copper = cv2.bitwise_and(board, cv2.bitwise_not(cv2.dilate(reference, kernel)))
    return cv2.bitwise_or(extra_copper, lost_copper)


def overlap(a, b) -> float:
    """Intersection over union: 1 for identical boxes, 0 for boxes that don't touch."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared
    return shared / total


def find_regions(board: np.ndarray, reference: np.ndarray) -> list[Box]:
    """Candidate boxes for one lined-up pair of black and white images."""
    height, width = board.shape
    join = np.ones((5, 5), np.uint8)
    found: list[Box] = []
    for tolerance in TOLERANCES:
        # Closing joins crumbs of the same defect into one patch.
        mask = cv2.morphologyEx(differences(board, reference, tolerance), cv2.MORPH_CLOSE, join)
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        pad = 7 + tolerance
        for x, y, w, h, area in stats[1:].tolist():
            if area < MIN_AREA:
                continue
            box = (max(x - pad, 0), max(y - pad, 0), min(x + w + pad, width), min(y + h + pad, height))  # fmt: skip
            if all(overlap(box, other) < 0.6 for other in found):
                found.append(box)
    return found
