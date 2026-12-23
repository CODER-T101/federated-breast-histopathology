# Federated learning for breast cancer histopathology: source code

Federated Learning-Based Privacy-Preserving Framework for Breast Cancer Detection and Histopathological Classification
(FTNCT09). This repository contains the source code and data splits that accompany the article and its Supplementary Material S1.

## Contents

| Folder | What it contains |
|---|---|
| `backend/` | Python code: data preparation and patient-level splitting, Flower server and hospital clients (FedAvg / FedProx), centralized baseline, patient-level differential privacy (Opacus accountant), evaluation with bootstrap confidence intervals, FastAPI service, Docker runtime for simulated hospitals, automated tests (`backend/tests`). |
| `frontend/` | React + TypeScript dashboard (Overview, Hospitals, Federated training, Predictions, Analytics, Privacy center). |
| `docker-compose.yml`, `.env.example` | PostgreSQL service for the hospital registry. |
| `USAGE.md` | Full installation and usage guide for the current version (used for S1, Part B). |
| `article_version/` | The exact code revision that produced the results reported in the article (S1, Part A: run 20261105_225255, specimen-level split, 5 rounds). |
| `splits/specimen_level/` | Train / validation / test and three hospital-client partitions used in the article (S1, Tables S1–S2). |
| `splits/patient_level/` | Patient-level five-fold assignment (`patient_folds.csv`), train / validation / test and client partitions used in S1, Part B (Table S8). |

Each split file lists one image per row: relative image path in the BreaKHis archive, class, specimen and magnification.
Trained weights and images are not included because of their size.

## Data

BreaKHis is publicly available from the Laboratório Visão Robótica e Imagem, Federal University of Paraná:
https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/
Extract it to `data/raw/BreaKHis/BreaKHis_v1/` (paths in the split files are relative to the project folder).

## Reproducing the results

Requirements: Python 3.12, Node.js 22, Docker Desktop, an NVIDIA GPU (recommended).

```bash
cd backend
python -m venv .venv && .venv/Scripts/activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
```

Then follow `USAGE.md`: "Data pipeline" builds the manifest and patient-level split, "Training" runs federated,
centralized and differentially private training, "Evaluation" produces the held-out results with confidence intervals
(S1 Tables S9–S13), and "Run the app" starts the API and dashboard. `pytest` in `backend/` runs the automated tests,
including the check that no patient appears in more than one split.

To reproduce the article's run (S1, Part A), use `article_version/` with the files in `splits/specimen_level/` copied
to `data/processed/`, following `article_version/INSTALLATION.md`.

## Settings

All training settings are listed in S1 (Table S3 for the article's run; Part B for the follow-up) and, for the current
version, in `backend/app/config.py`.
