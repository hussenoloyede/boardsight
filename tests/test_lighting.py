import cv2
import numpy as np
import pytest

from boardsight.detector import Detector
from boardsight.lighting import dim, inspect_with_fixed_cut, uneven
from boardsight.regions import light_on, prepare

LIGHTS = [lambda i: dim(i, 0.4), lambda i: dim(i, 0.2), lambda i: uneven(i, 0.1)]


def test_dim_and_uneven_do_what_they_say():
    white = np.full((10, 100), 200, np.uint8)
    assert (dim(white, 0.5) == 100).all()
    faded = uneven(white, 0.1)
    assert faded[0, 0] == 200 and faded[0, -1] == 20


def test_full_light_changes_nothing(board, reference):
    ready, lined_up, shift = prepare(board, reference)
    assert (ready == board).all() and (lined_up == reference).all() and shift == (0, 0)


@pytest.mark.parametrize("light", LIGHTS)
def test_poor_light_gives_the_same_black_and_white_picture(board, reference, light):
    assert (prepare(light(board), reference)[0] == board).all()


@pytest.mark.parametrize("light", LIGHTS)
def test_defects_are_still_found_in_poor_light(board, reference, light):
    found, _ = Detector().inspect(light(board), reference, 0.5)
    assert {d.name for d in found} == {"open", "spurious copper"}


def test_a_fixed_cut_fails_in_dim_light(board, reference):
    """The problem this solves: at 40% light, white is 102 and a cut at 127 turns it black."""
    found = inspect_with_fixed_cut(Detector(), dim(board, 0.4), reference)
    assert not [d for d in found if d.confidence >= 0.5 and d.name == "open"]


def test_a_large_copper_area_stays_copper(reference):
    cv2.rectangle(reference, (0, 0), (200, 319), 0, -1)
    assert (prepare(dim(reference, 0.4), reference)[0] == reference).all()


def test_a_reference_with_no_bare_board_does_not_crash():
    copper = np.zeros((100, 100), np.uint8)
    assert (light_on(copper, copper) == 255).all()
