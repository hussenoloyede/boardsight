"""Small drawn boards, so tests don't need the dataset."""

import cv2
import numpy as np
import pytest


def blank() -> np.ndarray:
    """White board with two black copper tracks and one pad."""
    image = np.full((320, 320), 255, np.uint8)
    cv2.rectangle(image, (40, 60), (280, 80), 0, -1)
    cv2.rectangle(image, (40, 200), (280, 220), 0, -1)
    cv2.circle(image, (160, 140), 22, 0, -1)
    return image


@pytest.fixture
def reference():
    return blank()


@pytest.fixture
def board():
    """The same board with a gap in the first track and loose copper at the bottom."""
    image = blank()
    cv2.rectangle(image, (150, 58), (162, 82), 255, -1)
    cv2.circle(image, (90, 270), 6, 0, -1)
    return image
