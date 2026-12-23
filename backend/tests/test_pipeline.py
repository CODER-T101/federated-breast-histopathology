"""End-to-end smoke tests on a tiny synthetic dataset (CPU, random init)."""
import pytest
from fastapi.testclient import TestClient

from app.federated.core import run_simulation
from app.federated.dp_core import run_dp_simulation
from app.ml.checkpoints import load_checkpoint
from app.ml.split_dataset import assign_patient_folds, fold_split
from app.ml.trainer import train_centralized


@pytest.fixture
def tiny(settings, image_manifest):
    for name, value in {
        "num_rounds": 2, "warmup_rounds": 1, "local_epochs": 1, "eval_crops": 1,
        "batch_size": 4, "dp_rounds": 1, "dp_sample_rate": 0.5, "num_folds": 3,
    }.items():
        setattr(settings, name, value)
    folds = assign_patient_folds(image_manifest, settings.num_folds, seed=0)
    return fold_split(image_manifest, folds, 0)


def _check(result, path):
    checkpoint = load_checkpoint(path)
    assert checkpoint["split_version"] == "patient_v1"
    assert 0.0 <= checkpoint["threshold"] <= 1.0
    assert checkpoint["round"] == result.get("best_round", result.get("best_epoch"))


def test_centralized_training(tiny, settings):
    path = settings.checkpoints_dir / "central.pth"
    result = train_centralized(tiny["train"], tiny["validation"], path, seed=0, pretrained=False)
    assert len(result["history"]) == 2
    _check(result, path)


@pytest.mark.parametrize("partition", ["iid", "feature_skew"])
def test_federated_simulation(tiny, settings, partition):
    path = settings.checkpoints_dir / f"fed_{partition}.pth"
    result = run_simulation(tiny["train"], tiny["validation"], partition, path, seed=0, pretrained=False)
    assert [r["round"] for r in result["history"]] == [0, 1, 2]
    assert path.with_name(path.stem + "_last.pth").is_file()
    _check(result, path)


def test_fedprox_simulation(tiny, settings):
    settings.fedprox_mu = 0.1
    path = settings.checkpoints_dir / "fedprox.pth"
    result = run_simulation(tiny["train"], tiny["validation"], "iid", path, seed=0, pretrained=False)
    assert load_checkpoint(path)["aggregation"] == "FedProx"
    _check(result, path)


def test_dp_simulation(tiny, settings):
    path = settings.checkpoints_dir / "dp.pth"
    result = run_dp_simulation(tiny["train"], tiny["validation"], "iid", path, seed=0, pretrained=False)
    assert 0 < result["epsilon"] <= settings.dp_target_epsilon + 0.05
    checkpoint = load_checkpoint(path)
    assert checkpoint["privacy"]["privacy_unit"] == "patient"
    _check(result, path)


def test_api_serves_trained_checkpoint(tiny, settings):
    from app.main import app
    from app.ml.serving import set_serving_checkpoint

    client = TestClient(app)
    assert client.get("/api/v1/health").json()["status"] == "ok"
    assert client.get("/api/v1/predictions/status").json()["available"] is False

    path = settings.checkpoints_dir / "central.pth"
    train_centralized(tiny["train"], tiny["validation"], path, seed=0, pretrained=False)
    set_serving_checkpoint(path)

    image = tiny["test"]["image_path"].iloc[0]
    with open(image, "rb") as handle:
        response = client.post("/api/v1/predictions/predict", files={"file": ("a.png", handle, "image/png")})
    body = response.json()
    assert response.status_code == 200, body
    assert body["prediction"] in ("benign", "malignant")
    assert body["checkpoint"] == "central.pth" and body["warnings"] == []

    files = [("files", (f"{i}.png", open(p, "rb"), "image/png"))
             for i, p in enumerate(tiny["test"]["image_path"].iloc[:3])]
    response = client.post("/api/v1/predictions/predict-specimen", files=files)
    assert response.status_code == 200 and response.json()["images"] == 3

    summary = client.get("/api/v1/experiments/summary").json()
    assert summary["experiment"]["configured_rounds"] == settings.num_rounds
    assert summary["validity"]["trustworthy"] is False  # nothing evaluated yet


def test_dp_hospital_sends_only_data_independent_values(tiny, settings):
    from app.federated.core import initial_arrays
    from app.federated.dp_core import DPLocalTrainer, dp_plan, dp_round_config

    hospital = DPLocalTrainer(1, tiny["train"], "iid")
    arrays, examples, metrics = hospital.fit(initial_arrays(0, pretrained=False), dp_round_config(1, dp_plan()))
    assert examples == 1  # equal FedAvg weight: the patient count stays private
    assert set(metrics) == {"hospital_id", "epsilon", "delta", "target_epsilon"}
    assert 0 < metrics["epsilon"] <= settings.dp_target_epsilon + 1e-6
    assert metrics["delta"] == settings.dp_delta


def test_overview_describes_the_served_run_not_a_newer_private_run(settings, monkeypatch):
    from fastapi.testclient import TestClient
    import json
    from app.api.v1 import experiments
    from app.main import app

    logs = settings.training_dir / "logs"

    def run(name, rounds, total, hospitals, mode=None):
        folder = logs / name
        (folder / "checkpoints").mkdir(parents=True)
        history = [{"round": r, "participating_hospitals": hospitals} for r in range(rounds + 1)]
        (folder / "round_history.json").write_text(json.dumps(history))
        (folder / "progress.json").write_text(json.dumps({"total_rounds": total, "hospitals": hospitals}))
        if mode:
            (folder / "run.json").write_text(json.dumps({"mode": mode}))
        checkpoint = folder / "checkpoints" / "model.pth"
        checkpoint.write_bytes(b"x")
        return checkpoint

    served = run("run_20260101_000000", 8, 8, 3)
    run("run_20260102_000000", 5, 5, 4, mode="dp")  # newer, private
    monkeypatch.setattr(experiments, "resolve_serving_checkpoint", lambda: (served, "serving.json"))

    summary = TestClient(app).get("/api/v1/experiments/summary").json()["experiment"]
    assert (summary["rounds_completed"], summary["configured_rounds"]) == (8, 8)
    assert summary["participating_hospitals"] == 3
    assert summary["run_id"] == "20260101_000000"

    # Without a served run, the newest standard (non-private) run is shown.
    monkeypatch.setattr(experiments, "resolve_serving_checkpoint", lambda: (None, "none"))
    summary = TestClient(app).get("/api/v1/experiments/summary").json()["experiment"]
    assert summary["rounds_completed"] == 8
