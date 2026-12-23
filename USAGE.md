# Federated Breast Cancer AI

Research prototype for privacy-preserving benign/malignant classification of
BreaKHis breast histopathology images, with simulated hospitals trained by
federated learning (Flower), optional patient-level differential privacy
(DP-SGD), a FastAPI backend and a React dashboard.

> Research use only. Predictions are not diagnoses. Do not upload identifiable
> patient data.

## Stack

- Frontend: React + TypeScript + Vite
- Backend: FastAPI + Uvicorn, PostgreSQL (hospital records only)
- ML: PyTorch (DenseNet121), Flower, Opacus (privacy accounting)

All settings (rounds, learning rates, ports, DP budget and so on) live in
`backend/app/config.py`. Override any of them with an `FBCA_` environment
variable or in `.env`, for example `FBCA_NUM_ROUNDS=10`.

## Setup

Requires Python 3.12, Node.js 22 LTS, and Docker Desktop (for PostgreSQL).

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt   # see the comment at the top for CUDA builds
```

```powershell
Copy-Item .env.example .env            # from the repository root; set a password
docker compose up -d
```

## Data pipeline

Put BreaKHis under `data/raw/BreaKHis/BreaKHis_v1/`, then run from `backend/`:

```powershell
python -m app.ml.dataset        # manifest with patient ids, project-relative paths
python -m app.ml.split_dataset  # patient-level 5-fold assignment + holdout split
python -m app.ml.partitions     # hospital partitions: iid, label_skew, feature_skew
python -m app.ml.demo_images    # dashboard demo images from held-out patients
```

**Every split is made by patient.** BreaKHis has several slides per patient
(82 slides from 70 patients). The original specimen-level split let 2 of the 13
test slides share a patient with training. `tests/test_data_splits.py` guards
against that regression.

- Holdout split: test = fold 0, validation = fold 1, train = folds 2–4.
- Hospital partitions:
  - `iid`: classes spread evenly across hospitals.
  - `label_skew`: hospitals have very different benign/malignant mixes. This was previously called `non_iid`, which is still accepted.
  - `feature_skew`: each hospital has its own simulated stain/scanner colour profile.

## Training

Centralized and federated training use the same schedule, so they can be
compared directly:

1. The first `warmup_rounds` rounds (or epochs) train only the classifier head.
2. The remaining rounds fine-tune DenseBlock4 and the head.
3. Both keep the checkpoint with the best validation specimen-level log loss.
4. Both use a fixed 0.5 decision threshold by default (`threshold_strategy`). Training
   samples classes equally, so 0.5 matches the model's balanced prior; tuning a threshold
   on ~14 validation patients proved unstable. The tuned strategies
   (`FBCA_THRESHOLD_STRATEGY=youden` or `sensitivity`) need far more validation data.
   `python -m app.ml.recalibrate --checkpoint <path>` re-applies the current strategy.

```powershell
python -m app.ml.trainer        # centralized baseline
```

### Simulated hospital network

Federated training runs on a simulated network in which **each hospital holds
only its own patients**:

```
simulation/
  network.json                    hospitals and their patient counts
  server/validation.csv, images/  the coordinator's validation patients
  hospital_1/hospital.json        name, id, partition
  hospital_1/data.csv, images/    hospital 1's patients, and nothing else
  hospital_2/ ...
```

- Patients are split into hospitals by `iid`, `label_skew` or
  `feature_skew`, for any number of hospitals from 2 to 10.
- Images are hard-linked from the dataset where possible, so the network
  takes no extra disk space.
- A hospital reads only paths inside its own folder; any other path is refused.
- Each round, hospitals send back only model weights (about 28 MB) and a few
  numbers such as their training loss.
- Note: the training set has only 10 benign patients. With many hospitals,
  each one has very little benign data.

On the dashboard's **Federated training** page, choose the number of hospitals
and where they run, then press Start. The network is rebuilt automatically
when the hospital count or distribution changes. Active hospitals registered
on the **Hospitals** page give the simulated hospitals their names.

| Runtime | How hospitals run | Isolation |
|---|---|---|
| Isolated processes | One local process per hospital, given only its own folder | Each process can only read its own folder |
| Docker containers | One container per hospital, plus a coordinator container, on a private Docker network | Each container mounts only its own folder, read-only, and can see no other data |

Docker needs Docker Desktop running. The first run builds the image
`fbca-federated` (about 10 GB, CUDA PyTorch), which takes several minutes.
Containers use the NVIDIA GPU through Docker Desktop's WSL 2 backend; if
the GPU isn't available, they fall back to the CPU and the dashboard warns.

From the command line (in `backend/`):

```powershell
python -m app.simulation.network --hospitals 4 --partition iid --names "City General,Riverside Clinic"
python -m app.federated.server --partition iid --validation-dir ..\simulation\server
python -m app.federated.run_client --data-dir ..\simulation\hospital_1    # one per hospital

python -m app.simulation.docker build                             # build the image
python -m app.simulation.docker compose --run-dir ..\artifacts\training\manual
docker compose -p fbca-sim -f ..\artifacts\training\manual\docker-compose.yml up
```

After a successful standard run, the dashboard updates
`artifacts/checkpoints/serving.json`, so the predictions API serves the new
model. Each run's logs, checkpoints, round history and generated
`docker-compose.yml` are kept in `artifacts/training/logs/run_<id>/`.

Training images are resized by their short side and randomly cropped, rotated
by right angles, and stain-augmented in HED colour space. Evaluation averages
three crops that together cover the whole image. Set `FBCA_FEDPROX_MU>0` to use
FedProx instead of FedAvg.

### Differential privacy

```powershell
python -m app.federated.dp_server --partition iid --validation-dir ..\simulation\server
python -m app.federated.dp_run_client --data-dir ..\simulation\hospital_1   # one per hospital
```

On the dashboard choose **Training mode → Differentially private**. A DP run
never replaces the model the Predictions page uses.

**Guarantee.** Each hospital's model updates are (ε, δ)-differentially
private with respect to adding or removing **one patient** (all of that
patient's slides and images), with ε ≤ `dp_target_epsilon` (default 8) and
δ = `dp_delta` (default 1e-5) over the whole run. Hospitals hold different
patients, so the same bound covers every patient. The noise is added at the
hospital, so the guarantee holds even against the coordinator.

**How it works (DP-SGD on the classifier head):**

- The backbone is the frozen, public ImageNet DenseNet121 with BatchNorm in
  eval mode, so each image's features depend only on that image. Only the
  classifier head is trained.
- Each step Poisson-samples patients (rate `dp_sample_rate`), clips each
  sampled patient's gradient to `dp_max_grad_norm`, adds Gaussian noise with
  std σ·C and divides by the expected batch size. Empty batches still take a
  noise-only step.
- σ is calibrated before training with Opacus's RDP accountant so that
  `dp_rounds` rounds land at or below the target ε.
- Sampling and noise use the OS cryptographic RNG; the noise follows Opacus's
  secure mode (sum of four normals), which reduces floating-point leakage.

**Who enforces it.** The coordinator proposes σ, the sampling rate and the
number of steps; each hospital checks them with its **own** accountant, δ and
target and refuses any round that would take it over budget. A misconfigured
or greedy coordinator cannot overspend a hospital's ε.

**What leaves a hospital:** the noisy model, its ε and δ, nothing else.
Patient counts and clipping statistics stay in the hospital's own log, and
FedAvg weights hospitals equally, because a patient count would reveal
whether a patient is in the data.

**Not covered:**

- the coordinator's own validation patients, used to monitor rounds and pick
  the best one;
- hyperparameters chosen by looking at results;
- repeated runs on the same patients: their ε add up, so each run's ε is
  only that run's cost.

## Evaluation

```powershell
# Holdout test set, at each model's validation threshold, with patient-level bootstrap CIs
python -m app.ml.evaluate `
  --checkpoint centralized=..\artifacts\checkpoints\centralized_densenet121.pth `
  --checkpoint federated=..\artifacts\checkpoints\federated_densenet121_iid.pth

# Patient-level cross-validation of every method (recommended for comparisons)
python -m app.experiments.cross_validate
python -m app.experiments.cross_validate --folds 0 1 --methods centralized federated_iid
python -m app.experiments.cross_validate --max-images-per-specimen 8   # quick run
```

Cross-validation trains each method on each fold, so every slide is tested
exactly once per seed. It reports:

- pooled metrics with 95% intervals;
- per-fold mean ± standard deviation;
- paired bootstrap AUC differences against the centralized baseline.

It uses the same federated code as the Flower processes, run in one process.

Results are written to `artifacts/metrics/` and shown on the dashboard's
**Analytics** page. Results from the old specimen-level split are flagged
there as not trustworthy.

## Run the app

```powershell
cd backend; uvicorn app.main:app --reload --host 127.0.0.1 --port 8000   # docs at /docs
cd frontend; npm install; npm run dev                                    # http://localhost:5173
```

The ML endpoints work without PostgreSQL; only `/hospitals` needs it.
`POST /api/v1/predictions/predict-specimen` accepts several images of one slide
and averages them, the same way the model was evaluated.

## Tests

```powershell
cd backend; python -m pytest
```

The tests use synthetic data and cover:

- patient-level splitting and partitions;
- metrics, thresholds and bootstrap intervals;
- checkpoint safety (`weights_only` loading);
- DP clipping, noise and ε calibration;
- end-to-end centralized, federated, FedProx and DP training;
- the predictions API.

## Known limitations

- Flower's `start_server` / `start_client` API is deprecated in Flower 1.42 but
  still works. Moving to `ServerApp` / `ClientApp` (`flwr run`) would change how
  the dashboard launches processes.
- The hospitals are simulated on one machine from one public dataset. The
  coordinator listens without TLS or hospital authentication, so it isn't
  ready for real hospitals over a real network.
