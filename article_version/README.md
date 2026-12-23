# Federated Breast Cancer AI

Research prototype for privacy-preserving breast tumour image classification using simulated hospital clients and federated learning.

## Initial development stack

- Frontend: React + TypeScript + Vite
- Backend: FastAPI + Uvicorn
- Infrastructure: PostgreSQL + Redis (Docker Compose)
- Planned ML layer: PyTorch + Flower + Opacus
- Planned optional encryption experiment: TenSEAL

## Prerequisites

- Node.js 22 LTS (Vite requires Node 20.19+ or 22.12+)
- Python 3.12
- Git
- Docker Desktop with the WSL 2 backend (for PostgreSQL and Redis)

## Start the backend

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

API docs: http://127.0.0.1:8000/docs

## Start the frontend

Open a second PowerShell terminal:

```powershell
cd frontend
npm install
npm run dev
```

Frontend: http://localhost:5173

## Start PostgreSQL and Redis

From the repository root, after creating `.env` from `.env.example`:

```powershell
Copy-Item .env.example .env
# Edit .env and replace the local password before using the database.
docker compose up -d
docker compose ps
```

The initial API health endpoint does not require the database yet. Database integration will be added in the next foundation step.

## Notes

- This scaffold does not yet train a model or make medical predictions.
- Do not use real patient-identifiable data in this prototype.
- Predictions, metrics, and privacy guarantees must only be presented after they are implemented and experimentally validated.
