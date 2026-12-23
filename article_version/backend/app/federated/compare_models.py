from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from app.ml.models import create_densenet121, get_device
from app.ml.torch_dataset import BreastCancerDataset
from app.ml.transforms import get_evaluation_transforms
from app.ml.trainer import evaluate_specimens, TEST_CSV, BATCH_SIZE


ROOT = Path(__file__).resolve().parents[3]
CHECKPOINT_DIR = ROOT / "artifacts" / "checkpoints"
METRICS_DIR = ROOT / "artifacts" / "metrics"

MODELS = {
    "Centralized": CHECKPOINT_DIR / "best_densenet121.pth",
    "Federated": CHECKPOINT_DIR / "federated_densenet121.pth",
}


def main():
    device = get_device()

    print("Device:", device)
    print("Loading untouched test dataset...")

    dataset = BreastCancerDataset(
        csv_path=TEST_CSV,
        transform=get_evaluation_transforms(),
    )

    test_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    print("Test images:", len(dataset))
    print("Test specimens:", dataset.data["specimen_id"].nunique())

    results = []

    for model_name, checkpoint_path in MODELS.items():

        print(f"\n========== {model_name.upper()} MODEL ==========")

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        model = create_densenet121(
            num_classes=2,
            pretrained=False,
            dropout=0.3,
        ).to(device)

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )

        model.eval()

        metrics = evaluate_specimens(
            model,
            test_loader,
            device,
        )

        print("Accuracy:", metrics["accuracy"])
        print("Precision:", metrics["precision"])
        print("Recall:", metrics["recall"])
        print("F1-score:", metrics["f1"])
        print("ROC-AUC:", metrics["roc_auc"])
        print("Confusion matrix:")
        print(metrics["confusion_matrix"])

        results.append({
            "model": model_name,
            **{
                key: value
                for key, value in metrics.items()
                if key != "confusion_matrix"
            },
        })

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    comparison = pd.DataFrame(results)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = METRICS_DIR / "federated_vs_centralized_test.csv"
    comparison.to_csv(output_path, index=False)

    print("\n========== FINAL COMPARISON ==========")
    print(comparison.to_string(index=False))
    print("\nSaved comparison:", output_path)


if __name__ == "__main__":
    main()
