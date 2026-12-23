"""Single-image inference using the saved federated DenseNet121 checkpoint.

This is a research demonstration endpoint, not a clinical diagnostic service.
"""
from __future__ import annotations

import csv
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import torch
from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from fastapi.responses import FileResponse

from app.ml.models import create_densenet121, get_device
from app.ml.transforms import get_evaluation_transforms

router = APIRouter(prefix="/predictions", tags=["Predictions"])

PROJECT_ROOT = Path(__file__).resolve().parents[4]
CHECKPOINT_PATH = PROJECT_ROOT / "artifacts" / "checkpoints" / "federated_densenet121.pth"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
CLASS_NAMES = ("benign", "malignant")
DEMO_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "demo_test_images.csv"
RAW_DATA_ROOT = (PROJECT_ROOT / "data" / "raw").resolve()


def _device():
    # Re-evaluate at runtime so the API works on CPU-only machines too.
    return get_device()


@lru_cache(maxsize=1)
def _load_model():
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Federated checkpoint not found: {CHECKPOINT_PATH}"
        )

    device = _device()
    model = create_densenet121(
        num_classes=2,
        pretrained=False,
        dropout=0.3,
    ).to(device)

    # This is the same checkpoint format used by federated/compare_models.py.
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )
    state_dict = checkpoint.get("model_state_dict") if isinstance(checkpoint, dict) else None
    if state_dict is None:
        raise RuntimeError(
            "Checkpoint does not contain the expected 'model_state_dict' entry."
        )

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, device

def _get_demo_images():
    """Load only the explicitly approved demo images from the CSV."""
    if not DEMO_CSV_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail="Demo image manifest was not found.",
        )

    images = {}

    try:
        with DEMO_CSV_PATH.open("r", encoding="utf-8-sig", newline="") as csv_file:
            reader = csv.DictReader(csv_file)

            required = {"label", "specimen_id", "magnification", "image_path"}
            if not required.issubset(set(reader.fieldnames or [])):
                raise HTTPException(
                    status_code=500,
                    detail="Demo CSV is missing required columns.",
                )

            for row in reader:
                specimen_id = row["specimen_id"].strip()
                label = row["label"].strip().lower()
                image_path = Path(row["image_path"]).resolve()

                # Reject paths outside the project's raw dataset directory.
                if not image_path.is_relative_to(RAW_DATA_ROOT):
                    continue

                if label not in CLASS_NAMES or not specimen_id:
                    continue

                if not image_path.is_file():
                    continue

                if specimen_id in images:
                    raise HTTPException(
                        status_code=500,
                        detail="Duplicate specimen ID in demo CSV.",
                    )

                images[specimen_id] = {
                    "specimen_id": specimen_id,
                    "actual": label,
                    "magnification": row["magnification"].strip(),
                    "image_name": image_path.name,
                    "image_path": image_path,
                }

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to read demo image manifest: {exc}",
        )

    return images


def _run_inference(image: Image.Image):
    """Run the saved federated model on an already-opened RGB image."""
    try:
        model, device = _load_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to load the federated checkpoint: {exc}",
        )

    try:
        tensor = get_evaluation_transforms()(image).unsqueeze(0).to(device)

        with torch.inference_mode():
            logits = model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0].detach().cpu()

        predicted_index = int(torch.argmax(probabilities).item())
        benign_probability = float(probabilities[0].item())
        malignant_probability = float(probabilities[1].item())

        return {
            "prediction": CLASS_NAMES[predicted_index],
            "confidence": float(probabilities[predicted_index].item()),
            "probabilities": {
                "benign": benign_probability,
                "malignant": malignant_probability,
            },
            "model": "Federated DenseNet121",
            "device": str(device),
            "disclaimer": (
                "Research prototype output only. This prediction is not a medical "
                "diagnosis and must not be used to make clinical decisions."
            ),
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {type(exc).__name__}: {exc}",
        )

@router.get("/status")
def prediction_status():
    available = CHECKPOINT_PATH.is_file()
    return {
        "available": available,
        "model": "Federated DenseNet121",
        "device": str(_device()),
        "message": (
            "Checkpoint found and ready to load on first prediction."
            if available
            else "Checkpoint missing. Expected artifacts/checkpoints/federated_densenet121.pth."
        ),
    }


@router.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPG, PNG, or WEBP image.",
        )

    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if not raw:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller.")

    try:
        with Image.open(BytesIO(raw)) as source:
            source.verify()
        with Image.open(BytesIO(raw)) as source:
            image = source.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.")

    return _run_inference(image)

@router.get("/demo-images")
def get_demo_images():
    images = _get_demo_images()

    return [
        {
            "specimen_id": item["specimen_id"],
            "actual": item["actual"],
            "magnification": item["magnification"],
            "image_name": item["image_name"],
            "image_url": (
                f"/api/v1/predictions/demo-images/"
                f"{item['specimen_id']}/image"
            ),
        }
        for item in images.values()
    ]


@router.get("/demo-images/{specimen_id}/image")
def get_demo_image(specimen_id: str):
    images = _get_demo_images()
    item = images.get(specimen_id)

    if item is None:
        raise HTTPException(status_code=404, detail="Demo image not found.")

    return FileResponse(
        path=item["image_path"],
        media_type="image/png",
        filename=item["image_name"],
    )


@router.post("/demo-images/{specimen_id}/predict")
def predict_demo_image(specimen_id: str):
    images = _get_demo_images()
    item = images.get(specimen_id)

    if item is None:
        raise HTTPException(status_code=404, detail="Demo image not found.")

    try:
        with Image.open(item["image_path"]) as source:
            image = source.convert("RGB")
    except (OSError, UnidentifiedImageError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="Unable to read the selected demo image.",
        )

    result = _run_inference(image)

    return {
        **result,
        "specimen_id": specimen_id,
        "actual": item["actual"],
        "correct": result["prediction"] == item["actual"],
        "magnification": item["magnification"],
    }