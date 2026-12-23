"""Active hospitals on the Hospitals page decide who trains; delete works."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.v1 import training as training_api
from app.db.session import Base, get_db
from app.main import app


@pytest.fixture
def client():
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture
def started(monkeypatch):
    calls = []
    monkeypatch.setattr(training_api, "start_training", lambda **kwargs: calls.append(kwargs) or {"ok": True})
    return calls


def use_active(names):
    app.dependency_overrides[training_api.active_hospital_names] = lambda: names


def test_every_active_hospital_takes_part(client, started):
    use_active(["AIIMS Delhi", "Tata Memorial", "CMC Vellore", "KEM Mumbai"])
    response = client.post("/api/v1/training/start?partition=iid&runtime=docker")
    assert response.status_code == 200
    assert started[0]["hospitals"] == 4
    assert started[0]["names"] == ["AIIMS Delhi", "Tata Memorial", "CMC Vellore", "KEM Mumbai"]
    assert started[0]["runtime"] == "docker"


@pytest.mark.parametrize("names,message", [
    (["Only One"], "at least 2 active"),
    ([f"H{i}" for i in range(11)], "At most 10"),
])
def test_too_few_or_too_many_active_hospitals_is_refused(client, started, names, message):
    use_active(names)
    response = client.post("/api/v1/training/start")
    assert response.status_code == 422
    assert message in response.json()["detail"]
    assert not started


def test_database_offline_falls_back_to_unnamed_hospitals(client, started, settings):
    use_active(None)
    response = client.post("/api/v1/training/start")
    assert response.status_code == 200
    assert started[0]["hospitals"] == settings.num_hospitals
    assert started[0]["names"] == []  # resets any old names to "Hospital 1", ...
    assert "database offline" in started[0]["warnings"][0]


def test_delete_hospital(client):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)

    def override():
        with Session() as db:
            yield db

    app.dependency_overrides[get_db] = override
    created = client.post("/api/v1/hospitals/", json={
        "hospital_code": "HOSP-9", "name": "Test Hospital", "city": "Pune", "country": "India",
    })
    assert created.status_code == 201, created.text
    hospital_id = created.json()["id"]

    assert client.delete(f"/api/v1/hospitals/{hospital_id}").status_code == 204
    assert client.get("/api/v1/hospitals/").json() == []
    assert client.delete(f"/api/v1/hospitals/{hospital_id}").status_code == 404
