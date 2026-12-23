from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from app.config import get_settings
from app.ml.paths import resolve_image_path
from app.ml.sampling import create_specimen_balanced_sampler
from app.ml.transforms import get_evaluation_transforms, get_train_transforms

REQUIRED_COLUMNS = {"image_path", "label_id", "specimen_id"}


def worker_options(num_workers: int) -> dict:
    """DataLoader worker settings that are safe inside Flower clients.

    Flower's gRPC threads make plain ``fork`` unsafe: a forked worker can
    abort. ``forkserver`` (``spawn`` on Windows) starts workers from a clean
    process instead.
    """
    if num_workers <= 0:
        return {"num_workers": 0}
    context = "spawn" if os.name == "nt" else "forkserver"
    return {"num_workers": num_workers, "multiprocessing_context": context, "persistent_workers": False}


def read_split(source: str | Path | pd.DataFrame) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        data = source.reset_index(drop=True)
    else:
        data = pd.read_csv(source, dtype={"patient_id": str})
    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if data.empty:
        raise ValueError(f"Dataset is empty: {source if not isinstance(source, pd.DataFrame) else 'dataframe'}")
    return data


class BreastCancerDataset(Dataset):
    def __init__(self, source, transform=None):
        self.data = read_split(source)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        with Image.open(resolve_image_path(row["image_path"])) as image:
            image = image.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return {
            "image": image,
            "label": torch.tensor(int(row["label_id"]), dtype=torch.long),
            "specimen_id": row["specimen_id"],
        }


def make_train_loader(source, transform=None, seed: int | None = None) -> DataLoader:
    settings = get_settings()
    dataset = BreastCancerDataset(source, transform or get_train_transforms())
    return DataLoader(
        dataset,
        batch_size=settings.batch_size,
        sampler=create_specimen_balanced_sampler(
            dataset.data, seed=settings.seed if seed is None else seed
        ),
        **worker_options(settings.num_workers),
        pin_memory=torch.cuda.is_available(),
    )


def make_eval_loader(source) -> DataLoader:
    settings = get_settings()
    return DataLoader(
        BreastCancerDataset(source, get_evaluation_transforms()),
        batch_size=settings.batch_size,
        shuffle=False,
        **worker_options(settings.num_workers),
        pin_memory=torch.cuda.is_available(),
    )
