"""Read-only endpoints for completed experiment artifacts."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/experiments", tags=["Experiments"])

# backend/app/api/v1/experiments.py -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[4]
METRICS_DIR = PROJECT_ROOT / "artifacts" / "metrics"


def _read_csv(filename: str) -> list[dict[str, Any]]:
    path = METRICS_DIR / filename
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    parsed: list[dict[str, Any]] = []
    for row in rows:
        converted: dict[str, Any] = {}
        for key, value in row.items():
            if value is None:
                converted[key] = None
                continue
            try:
                number = float(value)
                converted[key] = int(number) if number.is_integer() else number
            except (TypeError, ValueError):
                converted[key] = value
        parsed.append(converted)
    return parsed


@router.get("/summary")
def experiment_summary() -> dict[str, Any]:
    comparison = _read_csv("federated_vs_centralized_test.csv")
    training = _read_csv("training_history.csv")
    centralized_test = _read_csv("centralized_test_results.csv")

    rounds_path = METRICS_DIR / "federated_round_history.json"
    rounds: list[dict[str, Any]] = []
    if rounds_path.exists():
        try:
            rounds = json.loads(rounds_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise HTTPException(status_code=500, detail="Federated round history is invalid.") from exc

    if not comparison:
        raise HTTPException(
            status_code=404,
            detail=f"Experiment metrics not found in {METRICS_DIR}. Add federated_vs_centralized_test.csv.",
        )

    return {
        "experiment": {
            "name": "BreaKHis DenseNet121 Federated Experiment",
            "status": "completed",
            "algorithm": "FedAvg",
            "rounds_completed": len([item for item in rounds if item.get("round", 0) > 0]),
            "configured_rounds": 5,
            "local_epochs": 1,
            "participating_hospitals": 3,
            "total_hospitals": 3,
            "test_specimens": comparison[0].get("specimens", 13),
            "checkpoint": "artifacts/checkpoints/federated_densenet121.pth",
            "note": "Historical experiment results. This endpoint does not indicate that training is currently running.",
        },
        "rounds": rounds,
        "comparison": comparison,
        "centralized_training_history": training,
        "centralized_test": centralized_test[0] if centralized_test else None,
        "artifacts_available": {
            "round_history": bool(rounds),
            "comparison_csv": bool(comparison),
            "centralized_training_history": bool(training),
            "centralized_test_csv": bool(centralized_test),
        },
    }
