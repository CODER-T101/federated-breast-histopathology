import os
from pathlib import Path

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

from app.ml.transforms import (
    get_train_transforms,
    get_evaluation_transforms,
)

from app.ml.sampling import create_specimen_balanced_sampler

def normalize_image_path(image_path):
    """Convert Windows project paths to WSL paths when needed."""

    path = str(image_path)

    if os.name != "nt" and path.startswith("E:\\"):
        path = "/mnt/e/" + path[3:].replace("\\", "/")

    return Path(path)

class BreastCancerDataset(Dataset):

    def __init__(self, csv_path, transform=None):
        self.csv_path = Path(csv_path)
        self.data = pd.read_csv(self.csv_path)
        self.transform = transform

        required_columns = {"image_path", "label_id", "specimen_id"}
        missing = required_columns - set(self.data.columns)

        if missing:
            raise ValueError(f"Missing CSV columns: {missing}")

        if self.data.empty:
            raise ValueError(f"Dataset is empty: {self.csv_path}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]

        image_path = row["image_path"]
        label = int(row["label_id"])

        with Image.open(normalize_image_path(image_path)) as image:
            image = image.convert("RGB")

        if self.transform:
            image = self.transform(image)

        return {
            "image": image,
            "label": torch.tensor(label, dtype=torch.long),
            "specimen_id": row["specimen_id"],
        }


def create_dataloaders(
    train_csv,
    validation_csv,
    test_csv,
    batch_size=8,
    num_workers=0,
):
    # Training dataset
    train_dataset = BreastCancerDataset(
        train_csv,
        transform=get_train_transforms(),
    )

    # Specimen-balanced sampling
    train_sampler = create_specimen_balanced_sampler(
        train_dataset.data
    )

    # Validation dataset
    validation_dataset = BreastCancerDataset(
        validation_csv,
        transform=get_evaluation_transforms(),
    )

    # Test dataset
    test_dataset = BreastCancerDataset(
        test_csv,
        transform=get_evaluation_transforms(),
    )

    # Training loader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    # Validation loader - natural distribution
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    # Test loader - natural distribution
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, validation_loader, test_loader
