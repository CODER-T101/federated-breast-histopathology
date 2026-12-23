import numpy as np
import pandas as pd
import pytest

from app.ml.evaluation import (
    bootstrap_intervals,
    choose_threshold,
    compute_metrics,
    is_better,
    paired_bootstrap_difference,
    summarize,
    youden_threshold,
)


def test_compute_metrics_basic():
    metrics = compute_metrics([0, 0, 1, 1], [0.1, 0.6, 0.7, 0.9], threshold=0.5)
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]
    assert metrics["sensitivity"] == 1.0
    assert metrics["specificity"] == 0.5
    assert metrics["roc_auc"] == 1.0


def test_single_class_has_no_auc():
    assert compute_metrics([1, 1], [0.2, 0.9])["roc_auc"] is None


def test_per_row_thresholds():
    metrics = compute_metrics([0, 1], [0.4, 0.4], threshold=np.array([0.5, 0.3]))
    assert metrics["accuracy"] == 1.0
    assert metrics["threshold"] is None


@pytest.mark.parametrize("target", [0.5, 0.8, 0.95, 1.0])
def test_threshold_meets_target_sensitivity(target):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = np.clip(y * 0.3 + rng.uniform(0, 0.7, 200), 0, 1)
    threshold = choose_threshold(y, p, target)
    assert compute_metrics(y, p, threshold)["sensitivity"] >= target - 1e-12
    # Any higher threshold must break the target.
    assert compute_metrics(y, p, threshold + 1e-9)["sensitivity"] < target


def _predictions(n=40, seed=0):
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n // 2))
    return pd.DataFrame({
        "specimen_id": [f"s{i}" for i in range(n)],
        "patient_id": [f"p{i // 2}" for i in range(n)],
        "label_id": y,
        "malignant_probability": np.clip(y * 0.4 + rng.uniform(0, 0.6, n), 0, 1),
        "threshold": 0.5,
    })


def test_bootstrap_is_reproducible_and_brackets_point_estimate():
    predictions = _predictions()
    first = bootstrap_intervals(predictions, 0.5, samples=300, seed=1)
    second = bootstrap_intervals(predictions, 0.5, samples=300, seed=1)
    assert first == second
    point = compute_metrics(predictions["label_id"], predictions["malignant_probability"])
    low, high = first["accuracy"]
    assert low <= point["accuracy"] <= high


def test_paired_difference_of_identical_models_is_zero():
    predictions = _predictions()
    result = paired_bootstrap_difference(predictions, predictions, samples=200)
    assert result["mean_difference"] == 0
    assert result["ci95"] == [0, 0]


def test_summarize_reports_patients_and_cis():
    summary = summarize(_predictions(), samples=100)
    assert summary["patients"] == 20
    assert set(summary["ci95"]) >= {"accuracy", "roc_auc", "sensitivity"}


def test_is_better_direction():
    assert is_better("log_loss", 0.2, 0.3)
    assert not is_better("log_loss", 0.4, 0.3)
    assert is_better("roc_auc", 0.9, 0.8)
    assert not is_better("roc_auc", None, 0.8)
    assert is_better("roc_auc", 0.5, None)


def test_youden_separates_perfectly_separable_scores():
    y = [0, 0, 0, 1, 1, 1]
    p = [0.1, 0.2, 0.3, 0.6, 0.7, 0.9]
    threshold = youden_threshold(y, p)
    assert 0.3 < threshold < 0.6
    metrics = compute_metrics(y, p, threshold)
    assert metrics["sensitivity"] == 1.0 and metrics["specificity"] == 1.0


def test_youden_is_not_dragged_down_by_one_hard_positive():
    # The audit case: one low-scoring malignant specimen sent the
    # sensitivity rule to "everything malignant"; Youden keeps specificity.
    y = [0] * 6 + [1] * 12
    p = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45] + [0.12] + [0.7 + 0.02 * i for i in range(11)]
    assert choose_threshold(y, p, 0.95) == pytest.approx(0.12)
    metrics = compute_metrics(y, p, youden_threshold(y, p))
    assert metrics["specificity"] == 1.0
    assert metrics["sensitivity"] == pytest.approx(11 / 12)


def test_youden_single_class_falls_back():
    assert youden_threshold([1, 1], [0.3, 0.8]) == 0.5
