import json
import os
from pathlib import Path
from datetime import datetime, timezone


def _run_directory():
    configured = os.environ.get("FBCA_TRAINING_RUN_DIR")

    if not configured:
        return None

    return Path(configured)


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def update_progress(phase, current_round=None, **extra):
    directory = _run_directory()

    if directory is None:
        return

    progress_path = directory / "progress.json"

    if progress_path.exists():
        try:
            data = json.loads(progress_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
    else:
        data = {}

    data.update({
        "phase": phase,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    })

    if current_round is not None:
        data["current_round"] = current_round

    data.update(extra)
    _write_json(progress_path, data)


def record_round(metrics):
    directory = _run_directory()

    if directory is None:
        return

    history_path = directory / "round_history.json"

    if history_path.exists():
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            history = []
    else:
        history = []

    history = [
        item for item in history
        if item.get("round") != metrics.get("round")
    ]

    history.append(metrics)
    history.sort(key=lambda item: item["round"])

    _write_json(history_path, history)


def initialize_progress(total_rounds, hospitals, partition="iid"):
    update_progress(
        "initializing",
        current_round=0,
        total_rounds=total_rounds,
        hospitals=hospitals,
        partition=partition,
        round_history=[],
    )
