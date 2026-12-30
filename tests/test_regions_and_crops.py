import cv2
import numpy as np
import pytest

from boardsight.crops import SIZE, box_to_target, cut, target_to_box
from boardsight.regions import differences, find_regions, line_up, overlap, to_black_and_white


def shift(image, dx, dy):
    move = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(image, move, image.shape[::-1], flags=cv2.INTER_NEAREST, borderValue=255)


def test_identical_boards_have_no_regions(reference):
    assert find_regions(reference, reference) == []


def test_both_defects_are_found(board, reference):
    boxes = find_regions(board, reference)
    for truth in [(143, 53, 169, 87), (76, 256, 104, 284)]:
        assert max(overlap(b, truth) for b in boxes) > 0.5


@pytest.mark.parametrize("move", [(0, 0), (3, 0), (-2, 4), (1, -3)])
def test_a_shifted_reference_is_lined_up(board, reference, move):
    lined_up, found = line_up(board, shift(reference, *move))
    assert found == move
    # Away from the border nothing but the real defects should differ.
    assert cv2.countNonZero(cv2.bitwise_xor(lined_up, reference)[10:-10, 10:-10]) == 0


def test_an_edge_that_moved_less_than_the_tolerance_is_ignored(reference):
    thicker = cv2.erode(reference, np.ones((3, 3), np.uint8))  # copper grows by 1 pixel
    assert cv2.countNonZero(differences(thicker, reference, 2)) == 0
    assert cv2.countNonZero(differences(thicker, reference, 0)) > 0


def test_colour_images_become_black_and_white():
    colour = np.zeros((70, 70, 3), np.uint8)
    colour[:, :35] = 200
    assert set(np.unique(to_black_and_white(colour))) == {0, 255}


def test_overlap():
    assert overlap((0, 0, 10, 10), (0, 0, 10, 10)) == 1
    assert overlap((0, 0, 10, 10), (10, 0, 20, 10)) == 0
    assert overlap((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


@pytest.mark.parametrize("box", [(100, 100, 130, 140), (20, 20, 220, 60)])
def test_box_correction_can_be_undone(box):
    truth = (box[0] + 4, box[1] - 3, box[2] + 9, box[3] + 2)
    back = target_to_box(box, box_to_target(box, truth), 320, 320)
    assert back == pytest.approx(truth, abs=0.01)


def test_corrected_box_stays_inside_the_image():
    assert target_to_box((0, 0, 20, 20), [-0.5, -0.5, 1, 1], 320, 320)[:2] == (0, 0)


def test_crop_has_three_layers_and_the_defect_in_the_middle(board, reference):
    crop = cut(board, reference, (143, 53, 169, 87))
    assert crop.shape == (3, SIZE, SIZE)
    middle = SIZE // 2
    assert crop[0, middle, middle] == 255 and crop[1, middle, middle] == 0
    assert crop[2, middle, middle] == 255
