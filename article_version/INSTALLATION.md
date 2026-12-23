# Federated Breast Cancer AI — Dashboard Integration Patch

This patch adds a read-only historical experiment summary API and updates the React dashboard to display the completed five-round Flower run and the saved centralized-vs-federated test comparison. It preserves the existing hospital CRUD API and does not start training.

## Before applying

1. Stop the frontend and backend development servers.
2. Back up these existing files/folders:
   - `frontend/src/App.tsx`
   - `frontend/src/styles.css`
   - `frontend/src/services/api.ts`
   - `backend/app/main.py`
3. Extract this patch into the project root, allowing the `frontend/` and `backend/` folders to merge with your existing folders.

## Files in this patch

- `frontend/src/App.tsx`
- `frontend/src/styles.css`
- `frontend/src/services/api.ts`
- `backend/app/main.py`
- `backend/app/api/v1/experiments.py` (new)
- `artifacts/metrics/*.csv` and `artifacts/metrics/federated_round_history.json`

The CSVs are copied from the uploaded experiment artifacts. The JSON contains the server-log metrics for rounds 0–5, since the supplied CSVs do not contain Flower round history.

## Start backend (PowerShell)

```powershell
cd <project folder>\backend
python -m uvicorn app.main:app --reload
```

Check:

- `http://127.0.0.1:8000/api/v1/health`
- `http://127.0.0.1:8000/api/v1/experiments/summary`
- `http://127.0.0.1:8000/docs`

The experiment endpoint reads the metrics from the project-root `artifacts/metrics` folder. It returns historical results and does not imply a live training process.

## Start frontend (second PowerShell)

```powershell
cd <project folder>\frontend
npm run dev
```

Open the Vite URL shown in the terminal (normally `http://127.0.0.1:5173`).

## Current scope and limitations

- Overview, Federated training, Analytics and existing Hospitals management are connected to saved/backend data.
- Predictions remains an explicit placeholder; no inference endpoint was supplied in the dashboard source package.
- Privacy center reports current implementation status. This local Flower run used simulated clients and SSL disabled; it is not a production-secure multi-hospital deployment.
- Differential privacy remains experimental and homomorphic encryption is not implemented.
- The charts are historical, not live progress charts. This patch does not launch Flower or overwrite checkpoints.

## Troubleshooting

If `/api/v1/experiments/summary` returns 404, check that the CSV files exist at:
`<project folder>\artifacts\metrics\`

If the frontend reports backend offline, start FastAPI first and check the health URL above.


## Predictions module (this update)

This patch adds `POST /api/v1/predictions/predict` and `GET /api/v1/predictions/status`.
It loads the existing `artifacts/checkpoints/federated_densenet121.pth` checkpoint
using the same DenseNet121 architecture and evaluation transforms as the model
comparison script. No training or checkpoint modification is performed.

The first prediction loads the checkpoint into memory; subsequent requests reuse
the loaded model. Supported uploads: JPG, PNG, WEBP, up to 10 MB.

After extracting the patch into the project root, restart FastAPI and Vite.
Check `http://127.0.0.1:8000/api/v1/predictions/status` before uploading an image.
If the checkpoint is not found, verify the exact path:
`<project folder>\artifacts\checkpoints\federated_densenet121.pth`.

Predictions are research-only and are not medical diagnoses.
