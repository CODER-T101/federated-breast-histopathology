
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.hospital import Hospital
from app.schemas.hospital import HospitalCreate, HospitalRead

router = APIRouter(
    prefix="/hospitals",
    tags=["Hospitals"],
)


@router.post(
    "/",
    response_model=HospitalRead,
    status_code=status.HTTP_201_CREATED,
)
def create_hospital(
    hospital_data: HospitalCreate,
    db: Session = Depends(get_db),
):
    hospital = Hospital(**hospital_data.model_dump())

    db.add(hospital)

    try:
        db.commit()
        db.refresh(hospital)
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="Hospital code already exists.",
        )

    return hospital


@router.get("/", response_model=list[HospitalRead])
def get_hospitals(
    db: Session = Depends(get_db),
):
    statement = select(Hospital).order_by(Hospital.id)
    return db.scalars(statement).all()


@router.get("/{hospital_id}", response_model=HospitalRead)
def get_hospital(
    hospital_id: int,
    db: Session = Depends(get_db),
):
    hospital = db.get(Hospital, hospital_id)

    if hospital is None:
        raise HTTPException(
            status_code=404,
            detail="Hospital not found.",
        )

    return hospital


@router.patch("/{hospital_id}/status", response_model=HospitalRead)
def update_hospital_status(
    hospital_id: int,
    is_active: bool,
    db: Session = Depends(get_db),
):
    hospital = db.get(Hospital, hospital_id)

    if hospital is None:
        raise HTTPException(
            status_code=404,
            detail="Hospital not found.",
        )

    hospital.is_active = is_active
    db.commit()
    db.refresh(hospital)

    return hospital


@router.delete("/{hospital_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_hospital(
    hospital_id: int,
    db: Session = Depends(get_db),
):
    hospital = db.get(Hospital, hospital_id)

    if hospital is None:
        raise HTTPException(
            status_code=404,
            detail="Hospital not found.",
        )

    db.delete(hospital)
    db.commit()
