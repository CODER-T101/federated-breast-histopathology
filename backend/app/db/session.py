
import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

# Load .env from the project root
PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is missing from the project .env file.")

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    # Without a timeout, startup hangs forever at "Waiting for application startup" when PostgreSQL
    # accepts the connection but doesn't answer (e.g. Docker still starting). The ML endpoints don't
    # need the database, so give up after a few seconds and start anyway.
    connect_args={"connect_timeout": 5},
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)

Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
