
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from app.ml.models import create_densenet121, get_device
from app.ml.torch_dataset import BreastCancerDataset
from app.ml.transforms import get_evaluation_transforms


PROJECT_ROOT = Path(__file__).resolve().parents[3]

RUN_ID = "20261118_003112"

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "training"
    / "logs"
    / f"run_{RUN_ID}"
    / "checkpoints"
    / "federated_densenet121_non_iid.pth"
)

TEST_CSV = PROJECT_ROOT / "data" / "processed" / "test.csv"

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "metrics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 8


def main():
    device = get_device()

    print("Device:", device)
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Test dataset:", TEST_CSV)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    if not TEST_CSV.exists():
        raise FileNotFoundError(TEST_CSV)

    # Load the exact architecture used during federated training.
    model = create_densenet121(
        num_classes=2,
        pretrained=False,
        dropout=0.3,
    ).to(device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.eval()

    print("Checkpoint round:", checkpoint.get("round"))
    print("Aggregation:", checkpoint.get("aggregation"))

    dataset = BreastCancerDataset(
        csv_path=TEST_CSV,
        transform=get_evaluation_transforms(),
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # Aggregate predictions by specimen.
    specimen_results = {}

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(
                device,
                non_blocking=True,
            )

            labels = batch["label"].cpu().numpy()
            specimen_ids = batch["specimen_id"]

            with torch.amp.autocast(
                device_type=device.type,
                enabled=(device.type == "cuda"),
            ):
                logits = model(images)

            probabilities = torch.softmax(
                logits.float(),
                dim=1,
            ).cpu().numpy()

            for specimen_id, label, probability in zip(
                specimen_ids,
                labels,
                probabilities,
            ):
                if specimen_id not in specimen_results:
                    specimen_results[specimen_id] = {
                        "labels": [],
                        "probabilities": [],
                    }

                specimen_results[specimen_id]["labels"].append(
                    int(label)
                )

                specimen_results[specimen_id]["probabilities"].append(
                    probability
                )

    y_true = []
    y_prob = []
    prediction_rows = []

    for specimen_id, result in specimen_results.items():
        labels = result["labels"]

        if len(set(labels)) != 1:
            raise ValueError(
                f"Inconsistent labels for specimen: {specimen_id}"
            )

        mean_probability = np.mean(
            result["probabilities"],
            axis=0,
        )

        true_label = labels[0]
        predicted_label = int(np.argmax(mean_probability))

        y_true.append(true_label)
        y_prob.append(mean_probability)

        prediction_rows.append({
            "specimen_id": specimen_id,
            "true_label": true_label,
            "predicted_label": predicted_label,
            "benign_probability": float(mean_probability[0]),
            "malignant_probability": float(mean_probability[1]),
            "correct": true_label == predicted_label,
        })

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = np.argmax(y_prob, axis=1)

    if len(np.unique(y_true)) != 2:
        raise ValueError(
            "Test set must contain both classes for ROC-AUC."
        )

    metrics = {
        "model": "Federated Non-IID",
        "run_id": RUN_ID,
        "checkpoint_round": checkpoint.get("round"),
        "specimens": int(len(y_true)),
        "images": int(len(dataset)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, y_prob[:, 1])
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        ).tolist(),
    }

    metrics_path = OUTPUT_DIR / "non_iid_test_results.json"
    predictions_path = OUTPUT_DIR / "non_iid_specimen_predictions.csv"

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    pd.DataFrame(prediction_rows).to_csv(
        predictions_path,
        index=False,
    )

    print("\n========== NON-IID TEST RESULTS ==========")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nSaved metrics:", metrics_path)
    print("Saved predictions:", predictions_path)


if __name__ == "__main__":
    main()
