import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from applecount import classical, metrics  # noqa: E402
from applecount.data import boxes_from_mask  # noqa: E402


def test_boxes_from_mask():
    mask = np.zeros((20, 20), np.uint8)
    mask[2:6, 3:9] = 1
    mask[10:15, 10:12] = 7
    assert boxes_from_mask(mask).tolist() == [[3, 2, 9, 6], [10, 10, 12, 15]]


def test_each_truth_is_matched_once():
    truth = np.array([[0, 0, 10, 10]], np.float32)
    pred = np.array([[0, 0, 10, 10], [1, 1, 11, 11]], np.float32)
    assert metrics.match(pred, truth).tolist() == [True, False]


def test_average_precision_of_perfect_and_empty_predictions():
    truth = [np.array([[0, 0, 10, 10]], np.float32)]
    assert metrics.average_precision(truth, [np.array([0.9])], truth) == pytest.approx(1.0)
    assert metrics.average_precision([np.zeros((0, 4))], [np.zeros(0)], truth) == 0.0


def test_counting_scores():
    scores = metrics.counting_scores([10, 20], [12, 16])
    assert scores["mae"] == 3 and scores["bias"] == 1


def test_classical_splits_two_touching_apples():
    image = np.full((200, 200, 3), (40, 120, 40), np.uint8)
    cv2.circle(image, (80, 100), 25, (30, 30, 190), -1)
    cv2.circle(image, (122, 100), 25, (30, 30, 190), -1)
    assert len(classical.detect(image)) == 2


def test_classical_finds_nothing_in_foliage():
    assert len(classical.detect(np.full((100, 100, 3), (40, 120, 40), np.uint8))) == 0


def test_detector_decodes_a_single_peak():
    torch = pytest.importorskip("torch")
    from applecount.detector import STRIDE, decode

    heat, size, offset = torch.full((1, 1, 32, 32), -10.0), torch.zeros(1, 2, 32, 32), torch.zeros(1, 2, 32, 32)
    heat[0, 0, 10, 12] = 5.0
    size[0, :, 10, 12] = torch.tensor([4.0, 6.0])
    boxes, scores = decode(heat, size, offset)
    assert len(scores) == 1
    assert boxes[0].tolist() == [10 * STRIDE, 7 * STRIDE, 14 * STRIDE, 13 * STRIDE]
