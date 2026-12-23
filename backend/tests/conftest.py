"""Shared fixtures: an isolated settings environment and a tiny synthetic
BreaKHis-style dataset, so tests never touch the real data or artifacts."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from app.config import get_settings


@pytest.fixture
def settings(tmp_path, monkeypatch):
    root = tmp_path / "project"
    for name, value in {
        "FBCA_PROJECT_ROOT": root,
        "FBCA_RAW_DATASET_ROOT": root / "data" / "raw",
        "FBCA_PROCESSED_DIR": root / "data" / "processed",
        "FBCA_ARTIFACTS_DIR": root / "artifacts",
        "FBCA_SIMULATION_DIR": root / "simulation",
    }.items():
        monkeypatch.setenv(name, str(value))
    monkeypatch.delenv("FBCA_SERVE_CHECKPOINT", raising=False)
    get_settings.cache_clear()
    current = get_settings()
    current.processed_dir.mkdir(parents=True)
    yield current
    get_settings.cache_clear()


def make_manifest(
    benign_patients: int = 10,
    malignant_patients: int = 20,
    images_per_specimen: int = 2,
    root: Path | None = None,
    image_size=(140, 92),
    seed: int = 0,
) -> pd.DataFrame:
    """Synthetic manifest; every third patient has two slides. Writes PNGs
    under ``root`` when given."""
    rng = np.random.default_rng(seed)
    rows = []
    patients = [("B", "F", i) for i in range(benign_patients)] + [
        ("M", "DC", i) for i in range(malignant_patients)
    ]
    for cls, tumour, index in patients:
        patient = f"14-{10000 + index + (0 if cls == 'B' else 5000)}"
        slides = ["AB", "CD"] if index % 3 == 0 else [""]
        for slide in slides:
            specimen = f"SOB_{cls}_{tumour}-{patient}{slide}"
            for number in range(1, images_per_specimen + 1):
                path = f"{specimen}-40-{number:03d}.png"
                if root is not None:
                    full = Path(root) / path
                    full.parent.mkdir(parents=True, exist_ok=True)
                    shade = 60 if cls == "M" else 190
                    pixels = rng.normal(shade, 30, (image_size[1], image_size[0], 3))
                    Image.fromarray(pixels.clip(0, 255).astype("uint8")).save(full)
                    path = str(full)
                rows.append({
                    "image_path": path,
                    "label": "benign" if cls == "B" else "malignant",
                    "label_id": 0 if cls == "B" else 1,
                    "patient_id": patient,
                    "specimen_id": specimen,
                    "magnification": 40,
                    "image_number": number,
                })
    return pd.DataFrame(rows)


@pytest.fixture
def manifest():
    return make_manifest()


@pytest.fixture
def image_manifest(settings):
    return make_manifest(
        benign_patients=6, malignant_patients=9, images_per_specimen=2,
        root=settings.raw_dataset_root,
    )
