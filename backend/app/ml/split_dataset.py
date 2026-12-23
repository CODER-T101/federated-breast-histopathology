"""Patient-level cross-validation folds and the default holdout split.

BreaKHis has several slides (specimens) per patient, so splitting by specimen
lets the same patient appear in training and test. Every split here is made
by patient, stratified by label.

Run: python -m app.ml.split_dataset
"""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from app.config import get_settings
from app.ml.checkpoints import write_json
from app.ml.dataset import load_manifest


def assign_patient_folds(
    manifest: pd.DataFrame,
    num_folds: int,
    seed: int,
) -> pd.DataFrame:
    """Return one row per patient with its label and fold number."""
    patients = (
        manifest[["patient_id", "label"]]
        .drop_duplicates()
        .sort_values("patient_id")
        .reset_index(drop=True)
    )
    if patients["patient_id"].duplicated().any():
        raise ValueError("A patient has more than one label.")

    splitter = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
    patients["fold"] = -1
    for fold, (_, test_index) in enumerate(
        splitter.split(patients, patients["label"])
    ):
        patients.loc[test_index, "fold"] = fold
    return patients


def fold_split(
    manifest: pd.DataFrame,
    folds: pd.DataFrame,
    test_fold: int,
) -> dict[str, pd.DataFrame]:
    """Split images for one CV fold: test=k, validation=k+1, train=rest."""
    num_folds = int(folds["fold"].max()) + 1
    validation_fold = (test_fold + 1) % num_folds
    fold_of = dict(zip(folds["patient_id"], folds["fold"]))
    image_fold = manifest["patient_id"].map(fold_of)

    if image_fold.isna().any():
        raise ValueError("Some manifest patients have no fold assignment.")

    splits = {
        "train": manifest[~image_fold.isin([test_fold, validation_fold])],
        "validation": manifest[image_fold == validation_fold],
        "test": manifest[image_fold == test_fold],
    }
    assert_no_patient_leakage(splits)
    return {name: frame.reset_index(drop=True) for name, frame in splits.items()}


def assert_no_patient_leakage(splits: dict[str, pd.DataFrame]) -> None:
    names = list(splits)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            shared = set(splits[first]["patient_id"]) & set(splits[second]["patient_id"])
            if shared:
                raise AssertionError(
                    f"Patients shared between {first} and {second}: {sorted(shared)}"
                )


def load_folds() -> pd.DataFrame:
    settings = get_settings()
    if not settings.folds_path.exists():
        raise FileNotFoundError(
            f"{settings.folds_path} not found. Run: python -m app.ml.split_dataset"
        )
    return pd.read_csv(settings.folds_path, dtype={"patient_id": str})


def split_dataset() -> dict[str, pd.DataFrame]:
    settings = get_settings()
    manifest = load_manifest()
    folds = assign_patient_folds(manifest, settings.num_folds, settings.seed)
    folds.to_csv(settings.folds_path, index=False)

    splits = fold_split(manifest, folds, settings.holdout_fold)
    summary = {}
    for name, frame in splits.items():
        frame.to_csv(settings.split_csv(name), index=False)
        specimens = frame[["specimen_id", "label"]].drop_duplicates()
        summary[name] = {
            "patients": int(frame["patient_id"].nunique()),
            "specimens": int(len(specimens)),
            "images": int(len(frame)),
            "specimens_by_label": specimens["label"].value_counts().to_dict(),
        }
        print(f"\n{name.upper()}: {summary[name]}")

    write_json(settings.split_info_path, {
        "split_version": settings.split_version,
        "unit": "patient",
        "num_folds": settings.num_folds,
        "holdout_fold": settings.holdout_fold,
        "seed": settings.seed,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "splits": summary,
    })
    print("\nSUCCESS: no patient appears in more than one split.")
    return splits


if __name__ == "__main__":
    split_dataset()
