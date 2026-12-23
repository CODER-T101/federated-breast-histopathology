"""Inference with the served DenseNet121 checkpoint.

Research demonstration only, not a clinical diagnostic service.

The model was validated on *specimen-level* predictions: the average of all
images of a slide. ``/predict`` scores a single image, which is less reliable;
``/predict-specimen`` averages several images of one slide the same way the
evaluation does.
"""
from __future__ import annotations

import csv
import threading
from io import BytesIO
from pathlib import Path

import torch
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from app.config import get_settings
from app.ml.checkpoints import load_checkpoint
from app.ml.models import create_densenet121, get_device, predict_probabilities
from app.ml.paths import resolve_image_path
from app.ml.serving import resolve_serving_checkpoint
from app.ml.transforms import get_evaluation_transforms

router = APIRouter(prefix="/predictions", tags=["Predictions"])

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_SPECIMEN_IMAGES = 64
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
CLASS_NAMES = ("benign", "malignant")
DISCLAIMER = (
    "Research prototype output only. This prediction is not a medical diagnosis "
    "and must not be used to make clinical decisions."
)
SINGLE_IMAGE_NOTE = (
    "Single-image prediction. Reported model metrics are for specimen-level "
    "predictions that average all images of a slide; one image is less reliable."
)

_model_lock = threading.Lock()
_model_cache: dict = {}


def _demo_csv_path() -> Path:
    return get_settings().processed_dir / "demo_test_images.csv"


def _load_served_model():
    path, source = resolve_serving_checkpoint()
    if path is None:
        raise HTTPException(
            status_code=503,
            detail="No trained checkpoint found. Train a model or set FBCA_SERVE_CHECKPOINT.",
        )
    key = (str(path), path.stat().st_mtime)

    with _model_lock:
        if _model_cache.get("key") != key:
            try:
                checkpoint = load_checkpoint(path)
                device = get_device()
                model = create_densenet121(pretrained=False).to(device)
                model.load_state_dict(checkpoint["model_state_dict"], strict=True)
                model.eval()
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Unable to load checkpoint: {exc}") from exc

            settings = get_settings()
            warnings = []
            if checkpoint.get("threshold") is None:
                warnings.append("Checkpoint has no validation-selected threshold; using 0.5.")
            if checkpoint.get("split_version") != settings.split_version:
                warnings.append(
                    "Checkpoint was trained on the legacy specimen-level split, whose test "
                    "set shared patients with training. Retrain for trustworthy results."
                )
            _model_cache.update({
                "key": key,
                "model": model,
                "device": device,
                "info": {
                    "checkpoint": path.name,
                    "source": source,
                    "mode": checkpoint.get("mode", "federated"),
                    "partition": checkpoint.get("partition"),
                    "round": checkpoint.get("round"),
                    "threshold": float(checkpoint.get("threshold") or 0.5),
                    "target_sensitivity": checkpoint.get("target_sensitivity"),
                    "warnings": warnings,
                },
            })
        return _model_cache["model"], _model_cache["device"], _model_cache["info"]


def _infer(images: list[Image.Image]) -> dict:
    model, device, info = _load_served_model()
    transform = get_evaluation_transforms()
    try:
        malignant = []
        with torch.inference_mode():
            for start in range(0, len(images), 8):
                batch = torch.stack([transform(img) for img in images[start:start + 8]]).to(device)
                malignant.append(predict_probabilities(model, batch)[:, 1].cpu())
        malignant_probability = float(torch.cat(malignant).mean())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {type(exc).__name__}: {exc}") from exc

    threshold = info["threshold"]
    prediction = "malignant" if malignant_probability >= threshold else "benign"
    probabilities = {"benign": 1 - malignant_probability, "malignant": malignant_probability}
    model_name = f"{info['mode'].replace('_', ' ').title()} DenseNet121"
    if info.get("partition"):
        model_name += f" ({info['partition']})"

    return {
        "prediction": prediction,
        "confidence": probabilities[prediction],
        "probabilities": probabilities,
        "threshold": threshold,
        "images": len(images),
        "model": model_name,
        "checkpoint": info["checkpoint"],
        "device": str(device),
        "warnings": info["warnings"],
        "note": SINGLE_IMAGE_NOTE if len(images) == 1 else (
            f"Specimen-level prediction averaged over {len(images)} images."
        ),
        "disclaimer": DISCLAIMER,
    }


async def _read_upload(file: UploadFile) -> Image.Image:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail="Upload JPG, PNG, or WEBP images.")
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if not raw:
        raise HTTPException(status_code=400, detail="An uploaded image is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Each image must be 10 MB or smaller.")
    try:
        with Image.open(BytesIO(raw)) as source:
            source.verify()
        with Image.open(BytesIO(raw)) as source:
            return source.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="An uploaded file is not a valid image.") from exc


@router.get("/status")
def prediction_status():
    path, source = resolve_serving_checkpoint()
    return {
        "available": path is not None,
        "model": "DenseNet121",
        "checkpoint": path.name if path else None,
        "source": source,
        "device": str(get_device()),
        "message": (
            f"Serving {path.name} ({source}); loaded on first prediction."
            if path else "No checkpoint found. Train a model first."
        ),
    }


@router.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    return _infer([await _read_upload(file)])


@router.post("/predict-specimen")
async def predict_specimen(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one image.")
    if len(files) > MAX_SPECIMEN_IMAGES:
        raise HTTPException(status_code=413, detail=f"Upload at most {MAX_SPECIMEN_IMAGES} images.")
    return _infer([await _read_upload(file) for file in files])


def _get_demo_images() -> dict[str, dict]:
    settings = get_settings()
    csv_path = _demo_csv_path()
    if not csv_path.is_file():
        raise HTTPException(status_code=503, detail="Demo image manifest not found. "
                                                    "Run: python -m app.ml.demo_images")
    raw_root = settings.raw_dataset_root.resolve()
    images: dict[str, dict] = {}

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"label", "specimen_id", "magnification", "image_path"}
        if not required.issubset(reader.fieldnames or []):
            raise HTTPException(status_code=500, detail="Demo CSV is missing required columns.")

        for row in reader:
            specimen_id = row["specimen_id"].strip()
            label = row["label"].strip().lower()
            image_path = resolve_image_path(row["image_path"]).resolve()
            # Only serve files from inside the raw dataset directory.
            if not image_path.is_relative_to(raw_root) or not image_path.is_file():
                continue
            if label not in CLASS_NAMES or not specimen_id or specimen_id in images:
                continue
            images[specimen_id] = {
                "specimen_id": specimen_id,
                "actual": label,
                "magnification": row["magnification"].strip(),
                "image_name": image_path.name,
                "image_path": image_path,
            }
    return images


@router.get("/demo-images")
def get_demo_images():
    return [
        {
            "specimen_id": item["specimen_id"],
            "actual": item["actual"],
            "magnification": item["magnification"],
            "image_name": item["image_name"],
            "image_url": f"/api/v1/predictions/demo-images/{item['specimen_id']}/image",
        }
        for item in _get_demo_images().values()
    ]


@router.get("/demo-images/{specimen_id}/image")
def get_demo_image(specimen_id: str):
    item = _get_demo_images().get(specimen_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Demo image not found.")
    return FileResponse(path=item["image_path"], media_type="image/png", filename=item["image_name"])


@router.post("/demo-images/{specimen_id}/predict")
def predict_demo_image(specimen_id: str):
    item = _get_demo_images().get(specimen_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Demo image not found.")
    try:
        with Image.open(item["image_path"]) as source:
            image = source.convert("RGB")
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Unable to read the demo image.") from exc

    result = _infer([image])
    return {
        **result,
        "specimen_id": specimen_id,
        "actual": item["actual"],
        "correct": result["prediction"] == item["actual"],
        "magnification": item["magnification"],
    }
