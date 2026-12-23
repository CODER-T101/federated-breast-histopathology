"""Which checkpoint the predictions API serves.

Order of precedence:
1. ``FBCA_SERVE_CHECKPOINT`` (settings.serve_checkpoint);
2. ``artifacts/checkpoints/serving.json``, updated by the training manager
   after each successful dashboard run;
3. the default holdout federated checkpoint, then the legacy one.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from app.config import get_settings
from app.ml.checkpoints import write_json
from app.ml.paths import resolve_image_path


def resolve_serving_checkpoint() -> tuple[Path | None, str]:
    settings = get_settings()
    if settings.serve_checkpoint:
        return Path(settings.serve_checkpoint), "FBCA_SERVE_CHECKPOINT"

    pointer = settings.serving_pointer_path
    if pointer.is_file():
        try:
            # Stored relative to the project root so Windows and WSL agree.
            path = resolve_image_path(json.loads(pointer.read_text(encoding="utf-8"))["checkpoint"])
            if path.is_file():
                return path, "serving.json"
        except (OSError, KeyError, json.JSONDecodeError):
            pass

    for candidate in (
        settings.checkpoints_dir / "federated_densenet121_iid.pth",
        settings.checkpoints_dir / "federated_densenet121.pth",
    ):
        if candidate.is_file():
            return candidate, "default"
    return None, "none"


def set_serving_checkpoint(path: Path, **info) -> None:
    path = Path(path).resolve()
    try:
        stored = path.relative_to(get_settings().project_root.resolve()).as_posix()
    except ValueError:
        stored = str(path)
    write_json(get_settings().serving_pointer_path, {
        "checkpoint": stored,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        **info,
    })
