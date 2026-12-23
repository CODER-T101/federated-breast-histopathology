"""Frozen-backbone features for differentially private head training.

Under DP only the classifier head is trained. The ImageNet-pretrained
DenseNet121 backbone stays frozen, with its BatchNorm layers in eval mode,
so each image's features depend on that image alone. That makes it safe to
compute every image's features once and train the head on them, which is
orders of magnitude faster than re-running the backbone at every DP step.
"""
from __future__ import annotations

import hashlib

import torch
from torch.utils.data import DataLoader

from app.config import get_settings
from app.ml.models import extract_features
from app.ml.torch_dataset import BreastCancerDataset, worker_options
from app.ml.transforms import get_evaluation_transforms


def backbone_fingerprint(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in model.features.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


@torch.inference_mode()
def extract_unit_features(
    model: torch.nn.Module,
    data,
    device: torch.device,
    unit: str = "patient_id",
    transform=None,
) -> list[dict]:
    """Group per-image backbone features by privacy unit.

    Returns ``[{"unit_id", "label", "features": Tensor[n_images, 1024]}]``.
    Each image's features are averaged over the evaluation crops.
    """
    settings = get_settings()
    dataset = BreastCancerDataset(data, transform or get_evaluation_transforms())
    if unit not in dataset.data.columns:
        raise ValueError(f"Data has no {unit!r} column.")

    loader = DataLoader(dataset, batch_size=settings.batch_size, shuffle=False,
                        **worker_options(settings.num_workers))
    model.eval()
    chunks = []
    for batch in loader:
        images = batch["image"].to(device)
        batch_size, crops = images.shape[:2]
        features = extract_features(model, images.flatten(0, 1)).float()
        chunks.append(features.view(batch_size, crops, -1).mean(dim=1).cpu())

    features = torch.cat(chunks)
    frame = dataset.data.reset_index(drop=True)
    groups = []
    for unit_id, rows in frame.groupby(unit, sort=True):
        labels = rows["label_id"].unique()
        if len(labels) != 1:
            raise ValueError(f"{unit} {unit_id} has more than one label.")
        groups.append({
            "unit_id": unit_id,
            "label": int(labels[0]),
            "features": features[torch.as_tensor(rows.index.to_numpy(copy=True))],
        })
    return groups
