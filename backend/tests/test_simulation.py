"""The simulated hospital network: isolated folders, any hospital count,
client data loading and the Docker compose layout."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app.federated.client_data import resolve_client_data
from app.federated.core import hospital_updates
from app.ml.partitions import partition_patients
from app.ml.transforms import hospital_stain_shift
from app.simulation import docker as sim_docker
from app.simulation.network import (
    build_network,
    ensure_network,
    load_local_data,
    load_network,
    read_info,
)
from tests.conftest import make_manifest


@pytest.fixture
def splits(settings, image_manifest):
    """Write train/validation CSVs whose images exist on disk."""
    patients = sorted(image_manifest["patient_id"].unique())
    validation_patients = set(patients[::5])
    validation = image_manifest[image_manifest["patient_id"].isin(validation_patients)]
    train = image_manifest[~image_manifest["patient_id"].isin(validation_patients)]
    train.to_csv(settings.split_csv("train"), index=False)
    validation.to_csv(settings.split_csv("validation"), index=False)
    return train, validation


# ------------------------------------------------------------- partitions

@pytest.mark.parametrize("partition", ["iid", "label_skew", "feature_skew"])
@pytest.mark.parametrize("hospitals", [2, 3, 4, 6])
def test_partitions_work_for_any_hospital_count(manifest, partition, hospitals):
    result = partition_patients(manifest, partition, hospitals, seed=7)
    assert sorted(result["hospital_id"].unique()) == list(range(1, hospitals + 1))
    assert result.groupby("patient_id")["hospital_id"].nunique().max() == 1
    assert len(result) == len(manifest)


def test_label_skew_with_three_hospitals_keeps_historical_shares(manifest):
    result = partition_patients(manifest, "label_skew", 3, seed=7)
    benign = result[result["label"] == "benign"].groupby("hospital_id")["patient_id"].nunique()
    # 10 benign patients at 12.5% / 43.75% / 43.75%
    assert benign.to_dict() == {1: 1, 2: 5, 3: 4} or benign.to_dict() == {1: 1, 2: 4, 3: 5}


def test_label_skew_is_actually_skewed_for_other_counts(manifest):
    result = partition_patients(manifest, "label_skew", 5, seed=3)
    malignant_share = result.groupby("hospital_id")["label_id"].mean()
    assert malignant_share.max() - malignant_share.min() > 0.3


def test_too_many_hospitals_is_rejected(manifest):
    with pytest.raises(ValueError, match="at least one patient"):
        partition_patients(manifest, "iid", manifest["patient_id"].nunique() + 1, seed=0)


def test_every_hospital_gets_its_own_stain_profile():
    profiles = [hospital_stain_shift(i) for i in range(1, 9)]
    keys = {(tuple(p.alpha.flatten().tolist()), tuple(p.beta.flatten().tolist())) for p in profiles}
    assert len(keys) == 8


# ---------------------------------------------------------------- network

def test_build_network_isolates_each_hospital(settings, splits):
    train, validation = splits
    network = build_network(4, "iid", names=["North", "South"])
    root = settings.simulation_dir

    assert [h["name"] for h in network["hospitals"]] == ["North", "South", "Hospital 3", "Hospital 4"]
    seen_patients = set()
    for hospital in network["hospitals"]:
        folder = root / hospital["folder"]
        assert read_info(folder)["id"] == hospital["id"]
        data = load_local_data(folder)
        # Every image is a real file inside this hospital's folder.
        for path in data["image_path"]:
            assert Path(path).is_file()
            assert Path(path).resolve().is_relative_to(folder.resolve())
        patients = set(data["patient_id"])
        assert not patients & seen_patients, "a patient is in two hospitals"
        seen_patients |= patients
        assert hospital["images"] == len(data)
        # The raw CSV stores only folder-relative paths.
        raw = pd.read_csv(folder / "data.csv")
        assert all(p.startswith("images/") for p in raw["image_path"])

    assert seen_patients == set(train["patient_id"])
    server = load_local_data(root / "server", "validation.csv")
    assert set(server["patient_id"]) == set(validation["patient_id"])
    assert load_network()["num_hospitals"] == 4


def test_ensure_network_reuses_renames_and_rebuilds(settings, splits):
    first, rebuilt = ensure_network(3, "iid")
    assert rebuilt
    created = first["created_at"]

    again, rebuilt = ensure_network(3, "iid", names=["A", "B", "C"])
    assert not rebuilt and again["created_at"] == created
    assert read_info(settings.simulation_dir / "hospital_2")["name"] == "B"

    smaller, rebuilt = ensure_network(2, "label_skew")
    assert rebuilt and smaller["num_hospitals"] == 2
    assert not (settings.simulation_dir / "hospital_3").exists()


def test_hospital_cannot_read_outside_its_folder(settings, splits):
    build_network(2, "iid")
    folder = settings.simulation_dir / "hospital_1"
    data = pd.read_csv(folder / "data.csv")
    data.loc[0, "image_path"] = "../hospital_2/images/x.png"
    data.to_csv(folder / "data.csv", index=False)
    with pytest.raises(PermissionError, match="outside"):
        load_local_data(folder)


def test_build_refuses_to_delete_a_foreign_folder(settings, splits):
    settings.simulation_dir.mkdir(parents=True)
    (settings.simulation_dir / "important.txt").write_text("keep me")
    with pytest.raises(RuntimeError, match="refusing"):
        build_network(2, "iid")
    assert (settings.simulation_dir / "important.txt").exists()


def test_client_identity_comes_from_its_folder(settings, splits):
    build_network(3, "feature_skew", names=["Alpha", "Beta", "Gamma"])
    client = resolve_client_data(settings.simulation_dir / "hospital_3", None, None)
    assert (client.hospital_id, client.name, client.partition) == (3, "Gamma", "feature_skew")
    assert isinstance(client.data, pd.DataFrame) and len(client.data) > 0


def test_legacy_client_rejects_partitions_for_another_count(settings, monkeypatch):
    (settings.processed_dir / "partitions_info.json").write_text(json.dumps({"num_hospitals": 5}))
    with pytest.raises(SystemExit, match="5 hospitals"):
        resolve_client_data(None, 1, "iid")


# ------------------------------------------------------------------ docker

def test_compose_gives_each_container_only_its_own_folder(settings, splits, tmp_path):
    yaml = pytest.importorskip("yaml")
    network = build_network(3, "iid")
    run_dir = tmp_path / "run"
    path = sim_docker.write_compose(run_dir / "docker-compose.yml",
                                    sim_docker.compose_spec(network, run_dir, gpu=True))
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))

    services = spec["services"]
    assert set(services) == {"coordinator", "hospital_1", "hospital_2", "hospital_3"}
    for index in (1, 2, 3):
        hospital = services[f"hospital_{index}"]
        assert hospital["volumes"] == [
            f"{(settings.simulation_dir / f'hospital_{index}').resolve().as_posix()}:/data:ro"
        ]
        assert hospital["environment"]["FBCA_SERVER_HOST"] == "coordinator"
        assert hospital["command"][-2:] == ["--data-dir", "/data"]
        assert hospital["depends_on"]["coordinator"]["condition"] == "service_healthy"
        assert "deploy" in hospital
    coordinator = services["coordinator"]
    assert any(v.endswith(":/data:ro") and "/server" in v for v in coordinator["volumes"])
    assert any(v.endswith(":/run") for v in coordinator["volumes"])
    assert coordinator["environment"]["FBCA_SERVER_BIND_HOST"] == "0.0.0.0"
    assert coordinator["environment"]["FBCA_NUM_ROUNDS"] == str(settings.num_rounds)
    # No path settings leak into the containers.
    assert not any(k in coordinator["environment"] for k in ("FBCA_PROCESSED_DIR", "FBCA_PROJECT_ROOT"))


def test_compose_without_gpu_has_no_device_request(settings, splits, tmp_path):
    network = build_network(2, "iid")
    spec = sim_docker.compose_spec(network, tmp_path, gpu=False)
    assert all("deploy" not in service for service in spec["services"].values())


# ------------------------------------------------------------ server side

def test_hospital_updates_report_weights_only():
    def fit(hospital_id, name, examples, size):
        return (None, SimpleNamespace(
            num_examples=examples,
            parameters=SimpleNamespace(tensors=[b"x" * size]),
            metrics={"hospital_id": hospital_id, "hospital_name": name, "train_loss": 0.5},
        ))

    updates = hospital_updates([fit(2, "B", 10, 2_000_000), fit(1, "A", 5, 1_000_000)])
    assert [u["hospital_id"] for u in updates] == [1, 2]
    assert updates[0] == {"hospital_id": 1, "hospital_name": "A", "examples": 5,
                          "update_mb": 1.0, "train_loss": 0.5}


def test_empty_name_list_resets_old_names(settings, splits):
    ensure_network(2, "iid", names=["Old A", "Old B"])
    network, rebuilt = ensure_network(2, "iid", names=[])
    assert not rebuilt
    assert [h["name"] for h in network["hospitals"]] == ["Hospital 1", "Hospital 2"]
    unchanged, _ = ensure_network(2, "iid", names=None)
    assert [h["name"] for h in unchanged["hospitals"]] == ["Hospital 1", "Hospital 2"]
