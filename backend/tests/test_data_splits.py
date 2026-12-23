import pandas as pd
import pytest

from app.config import get_settings
from app.ml.paths import patient_id_from_specimen, resolve_image_path
from app.ml.partitions import partition_patients
from app.ml.sampling import create_specimen_balanced_sampler
from app.ml.split_dataset import assert_no_patient_leakage, assign_patient_folds, fold_split


@pytest.mark.parametrize("specimen, patient", [
    ("SOB_B_TA-14-16184CD", "14-16184"),
    ("SOB_B_TA-14-16184", "14-16184"),
    ("SOB_M_LC-14-15570C", "14-15570"),
    ("SOB_M_DC-14-2773", "14-2773"),
    ("SOB_B_PT-14-21998AB", "14-21998"),
])
def test_patient_id_parsing(specimen, patient):
    assert patient_id_from_specimen(specimen) == patient


def test_patient_id_rejects_garbage():
    with pytest.raises(ValueError):
        patient_id_from_specimen("not-a-specimen")


def test_resolve_legacy_windows_path_under_wsl(monkeypatch):
    monkeypatch.setattr("app.ml.paths.os.name", "posix")
    resolved = resolve_image_path(r"E:\Projects\X\data\a.png")
    assert resolved.as_posix() == "/mnt/e/Projects/X/data/a.png"


def test_resolve_relative_path(settings):
    assert resolve_image_path("data/raw/a.png") == settings.project_root / "data/raw/a.png"


def test_folds_are_patient_level_and_stratified(manifest):
    folds = assign_patient_folds(manifest, num_folds=5, seed=1)
    assert folds["patient_id"].is_unique
    assert set(folds["fold"]) == set(range(5))
    for _, fold in folds.groupby("fold"):
        assert set(fold["label"]) == {"benign", "malignant"}


def test_every_fold_split_is_leak_free_and_covers_each_patient_once(manifest):
    folds = assign_patient_folds(manifest, num_folds=5, seed=1)
    tested = []
    for fold in range(5):
        splits = fold_split(manifest, folds, fold)
        assert sum(len(frame) for frame in splits.values()) == len(manifest)
        tested += list(splits["test"]["patient_id"].unique())
    assert sorted(tested) == sorted(manifest["patient_id"].unique())


def test_leakage_detector_catches_shared_patient(manifest):
    patient = manifest["patient_id"].iloc[0]
    rows = manifest[manifest["patient_id"] == patient]
    with pytest.raises(AssertionError, match=patient):
        assert_no_patient_leakage({"train": rows.iloc[:1], "test": rows.iloc[1:]})


@pytest.mark.parametrize("partition", ["iid", "label_skew", "feature_skew", "non_iid"])
def test_partitions_keep_each_patient_in_one_hospital(manifest, partition):
    result = partition_patients(manifest, partition, num_hospitals=3, seed=0)
    assert len(result) == len(manifest)
    assert result.groupby("patient_id")["hospital_id"].nunique().max() == 1
    assert set(result["hospital_id"]) == {1, 2, 3}


def test_label_skew_is_skewed(manifest):
    result = partition_patients(manifest, "label_skew", num_hospitals=3, seed=0)
    share = (
        result.drop_duplicates("patient_id").groupby("hospital_id")["label_id"].mean()
    )
    assert share[1] > share[2] and share[1] > share[3]


def test_sampler_balances_classes(manifest):
    sampler = create_specimen_balanced_sampler(manifest)
    weights = pd.Series(sampler.weights.numpy())
    by_class = weights.groupby(manifest["label_id"].to_numpy()).sum()
    assert by_class[0] == pytest.approx(by_class[1])


def test_real_processed_splits_have_no_patient_leakage():
    """Guards the regression found in the audit, if the real data is present."""
    settings = get_settings()
    paths = {name: settings.split_csv(name) for name in ("train", "validation", "test")}
    if not all(path.exists() for path in paths.values()):
        pytest.skip("processed splits not present")
    splits = {name: pd.read_csv(path, dtype={"patient_id": str}) for name, path in paths.items()}
    for frame in splits.values():
        frame["patient_id"] = frame["specimen_id"].map(patient_id_from_specimen)
    assert_no_patient_leakage(splits)


def test_sampler_accepts_single_class_hospital(manifest):
    sampler = create_specimen_balanced_sampler(manifest[manifest["label_id"] == 1])
    assert sampler.weights.sum().item() == pytest.approx(1.0)
