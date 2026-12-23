
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.db.session import Base, engine
from app.models.hospital import Hospital
from app.api.v1.health import router as health_router
from app.api.v1.hospitals import router as hospitals_router
from app.api.v1.experiments import router as experiments_router
from app.api.v1.predictions import router as predictions_router
from app.api.v1.training import router as training_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Create database tables during application startup.
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title="Federated Breast Cancer AI API",
    version="0.2.0",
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

app.include_router(health_router, prefix="/api/v1")
app.include_router(hospitals_router, prefix="/api/v1")
app.include_router(experiments_router, prefix="/api/v1")
app.include_router(predictions_router, prefix="/api/v1")
app.include_router(training_router, prefix="/api/v1")


@app.get("/", tags=["root"])
def root():
    return {
        "name": "Federated Breast Cancer AI API",
        "status": "running",
        "docs": "/docs",
    }


