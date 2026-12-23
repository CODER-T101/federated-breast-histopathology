
from typing import Literal

from fastapi import APIRouter, HTTPException, Query

from app.training.manager import (
    get_logs,
    get_status,
    start_training,
    stop_training,
)

router = APIRouter(prefix="/training", tags=["training"])


@router.post("/start")
def start(
    partition: Literal["iid", "non_iid"] = Query(default="iid"),
):
    try:
        return start_training(partition=partition)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/status")
def status():
    return get_status()


@router.post("/stop")
def stop():
    return stop_training()


@router.get("/logs")
def logs(lines: int = Query(default=200, ge=1, le=2000)):
    return get_logs(lines=lines)
