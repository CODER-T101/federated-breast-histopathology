from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from app.config import get_settings
from app.simulation.network import MAX_HOSPITALS
from app.training.manager import (
    get_logs, get_network, get_status, latest_dp_run, start_training, stop_training,
)

router = APIRouter(prefix="/training", tags=["training"])

PartitionName = Literal["iid", "label_skew", "feature_skew", "non_iid"]


def active_hospital_names() -> list[str] | None:
    """Names of the active hospitals on the Hospitals page, oldest first.

    Returns None when the database cannot be reached.
    """
    try:
        from sqlalchemy import select

        from app.db.session import SessionLocal
        from app.models.hospital import Hospital

        with SessionLocal() as db:
            rows = db.scalars(select(Hospital).where(Hospital.is_active).order_by(Hospital.id))
            return [row.name for row in rows]
    except Exception:
        return None


@router.post("/start")
def start(
    partition: PartitionName = Query(default="iid"),
    mode: Literal["standard", "dp"] = Query(default="standard"),
    runtime: Literal["process", "docker"] = Query(default="process"),
    hospitals: int | None = Query(
        default=None, ge=2, le=MAX_HOSPITALS,
        description="Override the hospital count. By default every active "
                    "hospital on the Hospitals page takes part.",
    ),
    active: list[str] | None = Depends(active_hospital_names),
):
    warnings = []
    if active is None:
        hospitals = hospitals or get_settings().num_hospitals
        names: list[str] = []
        warnings.append(f"The hospital list is unavailable (database offline), so "
                        f"{hospitals} unnamed hospitals were used.")
    else:
        if hospitals is None:
            if len(active) < 2:
                raise HTTPException(422, f"Federated training needs at least 2 active hospitals; "
                                         f"{len(active)} active. Add or activate hospitals on the Hospitals page.")
            if len(active) > MAX_HOSPITALS:
                raise HTTPException(422, f"At most {MAX_HOSPITALS} hospitals can take part; {len(active)} "
                                         "are active. Deactivate some on the Hospitals page.")
            hospitals = len(active)
        names = active[:hospitals]

    try:
        return start_training(partition=partition, mode=mode, hospitals=hospitals,
                              runtime=runtime, names=names, warnings=warnings)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/status")
def status():
    return get_status()


@router.get("/network")
def network():
    """The simulated hospitals (counts only) and Docker availability."""
    return get_network()


@router.get("/dp/latest")
def dp_latest():
    """The most recent differentially private run, for the Privacy center."""
    return {"run": latest_dp_run()}


@router.post("/stop")
def stop():
    return stop_training()


@router.get("/logs")
def logs(lines: int = Query(default=200, ge=1, le=2000)):
    return get_logs(lines=lines)
