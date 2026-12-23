
from pathlib import Path
import torch

from app.ml.torch_dataset import create_dataloaders


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

train_loader, val_loader, test_loader = create_dataloaders(
    train_csv=PROCESSED_DIR / "train.csv",
    validation_csv=PROCESSED_DIR / "validation.csv",
    test_csv=PROCESSED_DIR / "test.csv",
    batch_size=8,
    num_workers=0,
)

batch = next(iter(train_loader))

print("GPU available:", torch.cuda.is_available())
print("Image tensor shape:", batch["image"].shape)
print("Labels:", batch["label"])
print("Specimen IDs:", batch["specimen_id"][:3])
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Testing batches:", len(test_loader))
