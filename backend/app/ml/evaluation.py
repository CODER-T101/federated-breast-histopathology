"""Specimen-level evaluation, threshold selection and bootstrap intervals.

The prediction for a specimen is the mean malignant probability over all of
its images (and over the evaluation crops of each image).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from app.ml.models import predict_probabilities

LOWER_IS_BETTER = {"log_loss", "image_loss"}
CI_METRICS = ("accuracy", "sensitivity", "specificity", "precision", "f1", "roc_auc")


@torch.inference_mode()
def predict_specimens(model, loader, device) -> tuple[pd.DataFrame, float]:
    """Return per-specimen predictions and the mean image-level loss."""
    model.eval()
    rows = []
    total_loss = 0.0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            probabilities = predict_probabilities(model, images)
        probabilities = probabilities.float().clamp(1e-7, 1 - 1e-7)
        total_loss += F.nll_loss(probabilities.log(), labels, reduction="sum").item()
        rows.append(pd.DataFrame({
            "specimen_id": list(batch["specimen_id"]),
            "label_id": labels.cpu().numpy(),
            "malignant_probability": probabilities[:, 1].cpu().numpy(),
        }))

    images = pd.concat(rows, ignore_index=True)
    if images.groupby("specimen_id")["label_id"].nunique().max() > 1:
        raise ValueError("A specimen has inconsistent labels.")

    specimens = images.groupby("specimen_id", sort=True).agg(
        label_id=("label_id", "first"),
        malignant_probability=("malignant_probability", "mean"),
        images=("label_id", "size"),
    ).reset_index()

    source = getattr(loader.dataset, "data", None)
    if source is not None and "patient_id" in source.columns:
        patient_of = source.drop_duplicates("specimen_id").set_index("specimen_id")["patient_id"]
        specimens["patient_id"] = specimens["specimen_id"].map(patient_of)

    return specimens, total_loss / len(images)


def compute_metrics(y_true, probability, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    probability = np.asarray(probability, dtype=float)
    threshold = np.asarray(threshold, dtype=float)
    y_pred = (probability >= threshold).astype(int)
    both_classes = len(np.unique(y_true)) == 2
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "specimens": int(len(y_true)),
        "threshold": float(threshold) if threshold.ndim == 0 else None,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probability)) if both_classes else None,
        "log_loss": float(log_loss(y_true, np.clip(probability, 1e-7, 1 - 1e-7), labels=[0, 1])),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def choose_threshold(y_true, probability, target_sensitivity: float) -> float:
    """Highest threshold whose sensitivity is at least ``target_sensitivity``.

    Taking the highest such threshold keeps specificity as high as possible.
    Falls back to 0.5 when the data has no malignant specimens.
    """
    y_true = np.asarray(y_true).astype(int)
    probability = np.asarray(probability, dtype=float)
    positives = probability[y_true == 1]
    if len(positives) == 0:
        return 0.5

    # Sensitivity >= target  <=>  at most floor((1 - target) * P) positives
    # fall below the threshold.
    allowed_misses = math.floor((1 - target_sensitivity) * len(positives) + 1e-9)
    return float(np.sort(positives)[allowed_misses])


def youden_threshold(y_true, probability) -> float:
    """Threshold maximising Youden's J (sensitivity + specificity - 1).

    Among equally good cut points the more sensitive (lower) one is kept, and
    the threshold is placed halfway to the next lower score so that it does
    not sit exactly on one specimen. Falls back to 0.5 with only one class.
    """
    y_true = np.asarray(y_true).astype(int)
    probability = np.asarray(probability, dtype=float)
    if len(np.unique(y_true)) < 2:
        return 0.5

    candidates = np.unique(probability)
    best_j, best_index = -np.inf, 0
    for index, cut in enumerate(candidates):
        predicted = probability >= cut
        sensitivity = predicted[y_true == 1].mean()
        specificity = (~predicted[y_true == 0]).mean()
        j = sensitivity + specificity - 1
        if j > best_j + 1e-12:  # strict: earlier (lower) cut wins ties
            best_j, best_index = j, index

    upper = candidates[best_index]
    lower = candidates[best_index - 1] if best_index > 0 else 0.0
    return float((upper + lower) / 2)


def select_threshold(
    y_true, probability, strategy: str, target_sensitivity: float, fixed: float = 0.5
) -> float:
    if strategy == "fixed":
        return float(fixed)
    if strategy == "youden":
        return youden_threshold(y_true, probability)
    if strategy == "sensitivity":
        return choose_threshold(y_true, probability, target_sensitivity)
    raise ValueError(f"Unknown threshold strategy {strategy!r}")


def _resample_indices(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Cluster bootstrap: draw groups (patients) with replacement."""
    unique, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == index) for index in range(len(unique))]
    chosen = rng.integers(0, len(unique), size=len(unique))
    return np.concatenate([members[index] for index in chosen])


def bootstrap_intervals(
    predictions: pd.DataFrame,
    threshold: float,
    samples: int = 2000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict:
    """Percentile intervals, resampling whole patients when ids are available."""
    groups = (
        predictions["patient_id"].to_numpy()
        if "patient_id" in predictions.columns
        else predictions["specimen_id"].to_numpy()
    )
    y_true = predictions["label_id"].to_numpy()
    probability = predictions["malignant_probability"].to_numpy()
    thresholds = np.broadcast_to(np.asarray(threshold, dtype=float), y_true.shape)
    rng = np.random.default_rng(seed)
    draws = {metric: [] for metric in CI_METRICS}

    for _ in range(samples):
        index = _resample_indices(groups, rng)
        metrics = compute_metrics(y_true[index], probability[index], thresholds[index])
        for metric in CI_METRICS:
            if metrics[metric] is not None:
                draws[metric].append(metrics[metric])

    alpha = (1 - confidence) / 2
    return {
        metric: (
            [float(np.quantile(values, alpha)), float(np.quantile(values, 1 - alpha))]
            if values else None
        )
        for metric, values in draws.items()
    }


def paired_bootstrap_difference(
    first: pd.DataFrame,
    second: pd.DataFrame,
    metric: str = "roc_auc",
    samples: int = 2000,
    seed: int = 42,
) -> dict:
    """Bootstrap the difference ``first - second`` on the same specimens."""
    merged = first.merge(
        second[["specimen_id", "malignant_probability", "threshold"]],
        on="specimen_id",
        suffixes=("_a", "_b"),
    )
    if len(merged) != len(first):
        raise ValueError("Both prediction sets must cover the same specimens.")

    groups = merged.get("patient_id", merged["specimen_id"]).to_numpy()
    y_true = merged["label_id"].to_numpy()
    rng = np.random.default_rng(seed)
    differences = []

    for _ in range(samples):
        index = _resample_indices(groups, rng)
        a = compute_metrics(y_true[index], merged["malignant_probability_a"].to_numpy()[index], merged["threshold_a"].to_numpy()[index])
        b = compute_metrics(y_true[index], merged["malignant_probability_b"].to_numpy()[index], merged["threshold_b"].to_numpy()[index])
        if a[metric] is not None and b[metric] is not None:
            differences.append(a[metric] - b[metric])

    differences = np.asarray(differences)
    return {
        "metric": metric,
        "mean_difference": float(differences.mean()),
        "ci95": [float(np.quantile(differences, 0.025)), float(np.quantile(differences, 0.975))],
        "probability_first_better": float((differences > 0).mean()),
    }


def summarize(predictions: pd.DataFrame, samples: int = 2000, seed: int = 42) -> dict:
    """Metrics plus bootstrap CIs for predictions that carry their own threshold.

    ``predictions`` needs ``label_id``, ``malignant_probability`` and
    ``threshold`` columns. Pooled cross-validation predictions can carry a
    different threshold per fold, so predictions are made row by row.
    """
    thresholds = predictions["threshold"].to_numpy()
    metrics = compute_metrics(
        predictions["label_id"], predictions["malignant_probability"], thresholds
    )
    metrics["threshold"] = (
        float(thresholds[0]) if np.allclose(thresholds, thresholds[0]) else "per-fold"
    )
    metrics["ci95"] = bootstrap_intervals(predictions, thresholds, samples, seed)
    if "patient_id" in predictions.columns:
        metrics["patients"] = int(predictions["patient_id"].nunique())
    return metrics


def is_better(metric: str, candidate: float | None, best: float | None) -> bool:
    if candidate is None or (isinstance(candidate, float) and math.isnan(candidate)):
        return False
    if best is None:
        return True
    return candidate < best if metric in LOWER_IS_BETTER else candidate > best
