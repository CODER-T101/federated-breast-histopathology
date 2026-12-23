"""Build the BreaKHis image manifest.

Run: python -m app.ml.dataset
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from app.config import get_settings
from app.ml.paths import patient_id_from_specimen, to_relative_path

FILENAME_PATTERN = re.compile(r"^(SOB_[BM]_.+?)-(\d{2,3})X?-(\d{3})$")

MANIFEST_COLUMNS = [
    "image_path",
    "label",
    "label_id",
    "patient_id",
    "specimen_id",
    "magnification",
    "image_number",
]


def extract_metadata(image_path: Path) -> dict:
    match = FILENAME_PATTERN.match(image_path.stem)
    if not match:
        raise ValueError(f"Invalid filename: {image_path.name}")

    specimen_id = match.group(1)
    parts = [part.lower() for part in image_path.parts]

    if "benign" in parts:
        label = "benign"
    elif "malignant" in parts:
        label = "malignant"
    else:
        raise ValueError(f"Cannot determine class for {image_path}")

    return {
        "image_path": to_relative_path(image_path),
        "label": label,
        "label_id": 0 if label == "benign" else 1,
        "patient_id": patient_id_from_specimen(specimen_id),
        "specimen_id": specimen_id,
        "magnification": int(match.group(2)),
        "image_number": int(match.group(3)),
    }


def build_manifest() -> pd.DataFrame:
    settings = get_settings()
    root = settings.raw_dataset_root

    if not root.exists():
        raise FileNotFoundError(f"BreaKHis dataset not found: {root}")

    rows = [extract_metadata(path) for path in root.rglob("*.png")]
    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS).sort_values(
        ["patient_id", "specimen_id", "magnification", "image_number"]
    )

    mixed = manifest.groupby("patient_id")["label"].nunique()
    if (mixed > 1).any():
        raise ValueError(
            "Patients with both benign and malignant slides: "
            f"{list(mixed[mixed > 1].index)}"
        )

    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(settings.manifest_path, index=False)

    print(f"Manifest created: {settings.manifest_path}")
    print(f"Images: {len(manifest)}")
    print(f"Specimens: {manifest['specimen_id'].nunique()}")
    print(f"Patients: {manifest['patient_id'].nunique()}")
    print(manifest.groupby("label")["patient_id"].nunique().to_string())
    return manifest


def load_manifest() -> pd.DataFrame:
    """Load the manifest, adding patient ids if it predates that column."""
    manifest = pd.read_csv(get_settings().manifest_path, dtype={"patient_id": str})
    if "patient_id" not in manifest.columns:
        manifest["patient_id"] = manifest["specimen_id"].map(patient_id_from_specimen)
    return manifest


if __name__ == "__main__":
    build_manifest()
