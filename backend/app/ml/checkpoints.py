"""Saving and loading model checkpoints safely.

Checkpoints are written with only tensors and plain Python values so that
they can be read back with ``torch.load(weights_only=True)``, which cannot
execute code embedded in a file.
"""
from __future__ import annotations

import json
import pickle
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from app.config import get_settings


def to_plain(value: Any) -> Any:
    """Convert numpy / torch scalars and containers to plain Python values."""
    if isinstance(value, dict):
        return {str(key): to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor) and value.dim() == 0:
        return value.item()
    return value


def save_checkpoint(path: Path, model: torch.nn.Module, **metadata: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
    }
    payload = {"model_state_dict": state, **to_plain(metadata)}
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    return path


def _is_trusted_location(path: Path) -> bool:
    artifacts = get_settings().artifacts_dir.resolve()
    try:
        path.resolve().relative_to(artifacts)
        return True
    except ValueError:
        return False


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict:
    """Load a checkpoint, refusing arbitrary pickles from outside artifacts/.

    Checkpoints written before this module existed may hold numpy scalars,
    which ``weights_only`` rejects. Those are only loaded in full-pickle mode
    when they live inside the project's own artifacts directory.
    """
    path = Path(path)
    try:
        checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    except pickle.UnpicklingError:
        if not _is_trusted_location(path):
            raise
        warnings.warn(
            f"{path.name} is a legacy checkpoint; loading it in full-pickle "
            "mode because it is inside the project's artifacts directory. "
            "Re-save it with app.ml.checkpoints.save_checkpoint.",
            stacklevel=2,
        )
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise RuntimeError(f"{path} does not contain a 'model_state_dict' entry.")
    return checkpoint


def write_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(to_plain(data), indent=2), encoding="utf-8")
    temporary.replace(path)
