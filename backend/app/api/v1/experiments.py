"""Read-only endpoints for completed experiment artifacts."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter

from app.config import get_settings
from app.ml.serving import resolve_serving_checkpoint

router = APIRouter(prefix="/experiments", tags=["Experiments"])

LEGACY_WARNING = (
    "These results come from the original specimen-level split, in which 2 of the 13 "
    "test specimens shared a patient with training and 3 shared a patient with "
    "validation. Rerun training and evaluation on the patient-level split."
)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, json.JSONDecodeError):
        return None


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    parsed = []
    for row in rows:
        converted: dict[str, Any] = {}
        for key, value in row.items():
            try:
                number = float(value)
                converted[key] = int(number) if number.is_integer() else number
            except (TypeError, ValueError):
                converted[key] = value
        parsed.append(converted)
    return parsed


def _holdout_comparison(settings) -> tuple[list[dict], str | None]:
    evaluation = _read_json(settings.metrics_dir / "holdout_evaluation.json")
    if evaluation and evaluation.get("results"):
        rows = [
            {
                "model": name,
                "specimens": result["specimens"],
                "patients": result.get("patients"),
                "accuracy": result["accuracy"],
                "precision": result["precision"],
                "recall": result["sensitivity"],
                "specificity": result["specificity"],
                "f1": result["f1"],
                "roc_auc": result["roc_auc"],
                "threshold": result["threshold"],
                "ci95": result["ci95"],
                "warnings": result.get("warnings", []),
            }
            for name, result in evaluation["results"].items()
        ]
        return rows, evaluation.get("split_version")
    return _read_csv(settings.metrics_dir / "federated_vs_centralized_test.csv"), None


def _served_run(settings, serving: Path | None) -> Path | None:
    """The training run that produced the served checkpoint, if it is one."""
    logs = (settings.training_dir / "logs").resolve()
    if serving is None:
        return None
    for parent in Path(serving).resolve().parents:
        if parent.parent == logs and parent.name.startswith("run_"):
            return parent
    return None


def _is_dp_run(run_dir: Path) -> bool:
    return (_read_json(run_dir / "run.json") or {}).get("mode") == "dp"


def _round_history(settings, run_dir: Path | None = None) -> tuple[list[dict], Path | None]:
    """Round history of the served model's run; otherwise the newest standard run.

    Differentially private runs are shown on the Privacy center, not as the
    headline experiment.
    """
    candidates = [run_dir] if run_dir else []
    candidates += [p for p in sorted((settings.training_dir / "logs").glob("run_*"), reverse=True)
                   if not _is_dp_run(p)]
    for candidate in candidates:
        history = _read_json(candidate / "round_history.json")
        if isinstance(history, list) and history:
            return history, candidate
    legacy = _read_json(settings.metrics_dir / "federated_round_history.json")
    return (legacy if isinstance(legacy, list) else []), None


@router.get("/summary")
def experiment_summary() -> dict[str, Any]:
    settings = get_settings()
    comparison, results_split = _holdout_comparison(settings)
    serving, serving_source = resolve_serving_checkpoint()
    rounds, run_dir = _round_history(settings, _served_run(settings, serving))
    progress = (_read_json(run_dir / "progress.json") or {}) if run_dir else {}
    trained = [r for r in rounds if r.get("round", 0) > 0]
    hospitals = progress.get("hospitals") or (trained[-1].get("participating_hospitals") if trained else None)         or settings.num_hospitals
    cross_validation = _read_json(settings.metrics_dir / "cross_validation.json")
    split_info = _read_json(settings.split_info_path)

    warnings = []
    if results_split != settings.split_version:
        warnings.append(LEGACY_WARNING)
    if comparison and comparison[0].get("specimens", 0) < 30:
        warnings.append(
            f"The holdout test set has only {comparison[0]['specimens']} specimens; one "
            "specimen moves accuracy by several points. Use the cross-validation results "
            "and confidence intervals to compare methods."
        )

    return {
        "experiment": {
            "name": "BreaKHis DenseNet121 Federated Experiment",
            "status": "completed" if comparison else "not_evaluated",
            "algorithm": "FedProx" if settings.fedprox_mu > 0 else "FedAvg",
            "rounds_completed": len(trained),
            "configured_rounds": int(progress.get("total_rounds") or settings.num_rounds),
            "run_id": run_dir.name.removeprefix("run_") if run_dir else None,
            "warmup_rounds": settings.warmup_rounds,
            "local_epochs": settings.local_epochs,
            "participating_hospitals": int(hospitals),
            "total_hospitals": int(hospitals),
            "test_specimens": comparison[0].get("specimens") if comparison else None,
            "checkpoint": serving.name if serving else None,
            "checkpoint_source": serving_source,
            "note": "Historical experiment results; this endpoint does not show live training.",
        },
        "validity": {
            "current_split_version": settings.split_version,
            "results_split_version": results_split,
            "trustworthy": results_split == settings.split_version,
            "warnings": warnings,
        },
        "split": split_info,
        "rounds": rounds,
        "comparison": comparison,
        "cross_validation": cross_validation,
        "centralized_training_history": _read_csv(settings.metrics_dir / "centralized_training_history.csv"),
        "artifacts_available": {
            "round_history": bool(rounds),
            "holdout_evaluation": results_split is not None,
            "legacy_comparison_csv": bool(comparison) and results_split is None,
            "cross_validation": cross_validation is not None,
        },
    }
