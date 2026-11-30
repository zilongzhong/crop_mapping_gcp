"""Metric definitions, checked against hand-computed values."""
import math

import numpy as np
import pytest

from evaluation.metrics import confusion_matrix, scores
from models.baselines import MajorityClassifier, sample_pixels

NAMES = ["other", "corn", "soybean"]


def test_confusion_drops_ignore():
    t = np.array([0, 1, 2, 255, 255])
    p = np.array([0, 1, 1, 2, 0])
    cm = confusion_matrix(t, p, 3)
    assert cm.tolist() == [[1, 0, 0], [0, 1, 0], [0, 1, 0]]


def test_confusion_rejects_bad_prediction():
    with pytest.raises(ValueError):
        confusion_matrix(np.array([0]), np.array([3]), 3)


def test_scores_hand_computed():
    #            pred: other corn soy
    cm = np.array([[50, 5, 5],     # truth other
                   [10, 20, 0],    # truth corn
                   [0, 5, 5]])     # truth soybean
    s = scores(cm, NAMES)
    assert s["overall_accuracy"] == pytest.approx(75 / 100)
    corn = s["per_class"]["corn"]            # tp 20, fp 10, fn 10
    assert corn["precision"] == pytest.approx(20 / 30)
    assert corn["recall"] == pytest.approx(20 / 30)
    assert corn["f1"] == pytest.approx(40 / 60)
    assert corn["iou"] == pytest.approx(20 / 40)
    soy = s["per_class"]["soybean"]          # tp 5, fp 5, fn 5
    assert soy["iou"] == pytest.approx(5 / 15)
    other_iou = 50 / (50 + 10 + 10)
    assert s["mean_iou"] == pytest.approx((other_iou + 0.5 + 1 / 3) / 3)
    assert s["n_pixels"] == 100


def test_f1_equals_dice_and_iou_relation():
    cm = np.array([[30, 7, 3], [4, 25, 6], [2, 8, 15]])
    for v in scores(cm, NAMES)["per_class"].values():
        assert v["f1"] == pytest.approx(2 * v["iou"] / (1 + v["iou"]))


def test_never_predicted_class_scores_zero():
    cm = np.array([[10, 0, 0], [5, 0, 0], [5, 0, 0]])   # majority-style prediction
    s = scores(cm, NAMES)
    assert s["per_class"]["corn"]["f1"] == 0 and s["per_class"]["corn"]["iou"] == 0
    assert s["per_class"]["corn"]["precision"] == 0
    assert s["overall_accuracy"] == pytest.approx(0.5)
    assert s["macro_f1"] == pytest.approx((2 * 10 / (20 + 10)) / 3)


def test_absent_class_is_nan_and_excluded():
    cm = np.array([[8, 2, 0], [1, 9, 0], [0, 0, 0]])
    s = scores(cm, NAMES)
    assert math.isnan(s["per_class"]["soybean"]["f1"])
    f1s = [s["per_class"][n]["f1"] for n in ("other", "corn")]
    assert s["macro_f1"] == pytest.approx(np.mean(f1s))


def test_perfect_prediction():
    y = np.random.default_rng(0).integers(0, 3, 1000)
    s = scores(confusion_matrix(y, y, 3), NAMES)
    assert s["overall_accuracy"] == s["macro_f1"] == s["mean_iou"] == 1.0


def test_majority_classifier():
    m = MajorityClassifier().fit(np.array([0, 1, 1, 2, 1]), 3)
    assert m.class_ == 1 and m.predict(np.zeros((4, 21))).tolist() == [1, 1, 1, 1]


def test_sample_pixels_without_replacement():
    X = np.arange(100)[:, None]
    y = np.arange(100)
    sx, sy = sample_pixels(X, y, 30, np.random.default_rng(0))
    assert len(set(sy.tolist())) == 30 and (sx[:, 0] == sy).all()
    assert len(sample_pixels(X, y, 500, np.random.default_rng(0))[1]) == 100


# ---- ensemble (soft voting) ----

def test_ensemble_soft_voting_uses_confidence():
    from models.ensemble import combine
    a = np.array([[0.40, 0.35, 0.25]])     # member A weakly says "other"
    b = np.array([[0.05, 0.90, 0.05]])     # member B strongly says "corn"
    assert combine([a, b], [0.5, 0.5]).argmax(-1).tolist() == [1]


def test_ensemble_weights_are_normalised():
    from models.ensemble import combine
    a = np.array([[1.0, 0.0, 0.0]])
    b = np.array([[0.0, 1.0, 0.0]])
    np.testing.assert_allclose(combine([a, b], [3, 1]), [[0.75, 0.25, 0.0]])
    np.testing.assert_allclose(combine([a, b], [1, 1]).sum(-1), [1.0])


@pytest.mark.parametrize("weights", [[1.0], [0, 0], [-1, 2]])
def test_ensemble_rejects_bad_weights(weights):
    from models.ensemble import combine
    with pytest.raises(ValueError):
        combine([np.ones((1, 3)), np.ones((1, 3))], weights)


# ---- class weights (train.class_weight) ----

def test_class_weights_none_is_ones():
    from models.train import class_weights
    np.testing.assert_array_equal(class_weights(np.array([0, 1, 2]), 3, 255, "none"), [1, 1, 1])


def test_class_weights_balanced_inverse_frequency_mean_one():
    from models.train import class_weights
    y = np.array([0] * 6 + [1] * 3 + [2] * 1 + [255] * 5)
    w = class_weights(y, 3, 255, "balanced")
    np.testing.assert_allclose(w, [10 / 18, 10 / 9, 10 / 3], rtol=1e-6)
    lab = y[y != 255]
    assert w[lab].mean() == pytest.approx(1.0)          # labelled-pixel mean weight is 1


def test_class_weights_reject_missing_class_and_bad_mode():
    from models.train import class_weights
    with pytest.raises(ValueError):
        class_weights(np.array([0, 0, 1]), 3, 255, "balanced")
    with pytest.raises(ValueError):
        class_weights(np.array([0, 1, 2]), 3, 255, "sqrt")
