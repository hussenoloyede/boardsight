import numpy as np
import pytest

from boardsight.detector import Defect, Detector, decode, keep_best, softmax
from boardsight.scoring import match, score

TRUTH = [(0, 0, 10, 10, 1), (50, 50, 60, 60, 2)]


def test_second_box_on_one_defect_is_a_false_alarm():
    predictions = [((0, 0, 10, 10), 1, 0.6), ((1, 0, 11, 10), 1, 0.9)]
    assert match(predictions, TRUTH) == [False, True]


def test_right_place_but_wrong_name_is_wrong():
    assert match([((0, 0, 10, 10), 3, 0.9)], TRUTH) == [False]


def test_score_counts_misses_and_false_alarms():
    predictions = [((0, 0, 10, 10), 1, 0.9), ((100, 100, 110, 110), 2, 0.8)]
    out = score([(predictions, TRUTH)], 0.5)
    assert (out["found"], out["missed"], out["false_alarms"]) == (1, 1, 1)
    assert out["f1"] == pytest.approx(0.5)


def test_perfect_predictions_score_one():
    truth = [(20 * k, 0, 20 * k + 10, 10, k) for k in range(1, 7)]
    predictions = [(t[:4], t[4], 0.9) for t in truth]
    out = score([(predictions, truth)], 0.5)
    assert out["f1"] == 1 and out["mean_average_precision"] == pytest.approx(1)


def test_threshold_removes_unsure_predictions():
    out = score([([((0, 0, 10, 10), 1, 0.4)], TRUTH)], 0.5)
    assert out["found"] == 0 and out["false_alarms"] == 0


def test_softmax_and_duplicates():
    assert softmax(np.array([[1000.0, 0.0]])).tolist() == [[1.0, 0.0]]
    a, b = Defect((0, 0, 10, 10), 1, 0.7), Defect((1, 1, 11, 11), 2, 0.9)
    assert keep_best([a, b]) == [b]


def test_decode_never_reports_the_background_class():
    scores = np.array([[9.0, 1.0, 0, 0, 0, 0, 0]])
    found = decode([(10, 10, 40, 40)], scores, np.array([[0, 0, 0.4, 0.4]]), (100, 100))
    assert found[0].kind == 1 and found[0].confidence < 0.01


def test_detector_names_an_open_and_loose_copper(board, reference):
    found, shift = Detector().inspect(board, reference, 0.5)
    assert shift == (0, 0)
    assert {d.name for d in found} == {"open", "spurious copper"}


def test_different_sizes_are_refused(board):
    with pytest.raises(ValueError, match="same size"):
        Detector().inspect(board, board[:100], 0.5)
