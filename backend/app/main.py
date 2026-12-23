import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.exc import OperationalError

from app.api.v1.experiments import router as experiments_router
from app.api.v1.health import router as health_router
from app.api.v1.hospitals import router as hospitals_router
from app.api.v1.predictions import router as predictions_router
from app.api.v1.training import router as training_router
from app.db.session import Base, engine
from app.models.hospital import Hospital  # noqa: F401  (registers the table)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        Base.metadata.create_all(bind=engine)
    except OperationalError as exc:
        # The ML endpoints work without PostgreSQL; only /hospitals needs it.
        logger.warning("Database unavailable, hospital endpoints will fail: %s", exc)
    yield


app = FastAPI(
    title="Federated Breast Cancer AI API",
    version="0.3.0",
    description="Backend API for a federated-learning research prototype.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:5174",
        "http://localhost:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

for router in (health_router, hospitals_router, experiments_router, predictions_router, training_router):
    app.include_router(router, prefix="/api/v1")


@app.get("/", tags=["root"])
def root():
    return {"name": "Federated Breast Cancer AI API", "status": "running", "docs": "/docs"}
