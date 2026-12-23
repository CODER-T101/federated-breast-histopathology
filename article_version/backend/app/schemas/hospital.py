
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class HospitalCreate(BaseModel):
    hospital_code: str = Field(min_length=2, max_length=50)
    name: str = Field(min_length=2, max_length=150)
    city: str = Field(min_length=2, max_length=100)
    country: str = Field(default="India", max_length=100)
    dataset_name: str | None = Field(default=None, max_length=100)


class HospitalRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    hospital_code: str
    name: str
    city: str
    country: str
    dataset_name: str | None
    is_active: bool
    created_at: datetime
