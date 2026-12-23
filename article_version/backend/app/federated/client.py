from pathlib import Path

import flwr as fl
import numpy as np
import torch
from torch.utils.data import DataLoader

from app.ml.models import create_densenet121, unfreeze_last_block, get_device
from app.ml.torch_dataset import BreastCancerDataset
from app.ml.transforms import get_train_transforms
from app.ml.sampling import create_specimen_balanced_sampler
from app.ml.trainer import train_one_epoch


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

BATCH_SIZE = 8
NUM_WORKERS = 0
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001


def get_model_parameters(model):
    return [
        value.detach().cpu().numpy()
        for value in model.state_dict().values()
    ]


def set_model_parameters(model, parameters):
    state_dict = model.state_dict()

    if len(parameters) != len(state_dict):
        raise ValueError("Received model parameters have an incorrect length.")

    updated_state_dict = {}

    for (name, old_value), new_value in zip(
        state_dict.items(), parameters
    ):
        new_tensor = torch.as_tensor(
            new_value,
            dtype=old_value.dtype,
            device=old_value.device,
        )

        if new_tensor.shape != old_value.shape:
            raise ValueError(f"Parameter shape mismatch: {name}")

        updated_state_dict[name] = new_tensor

    model.load_state_dict(updated_state_dict, strict=True)


class HospitalClient(fl.client.NumPyClient):

    def __init__(self, hospital_id, partition="iid"):
        self.hospital_id = int(hospital_id)

        if partition not in ("iid", "non_iid"):
            raise ValueError(
                "Partition must be either 'iid' or 'non_iid'."
            )

        self.partition = partition
        self.device = get_device()

        if partition == "iid":
            filename = f"hospital_{self.hospital_id}.csv"
        else:
            filename = f"hospital_{self.hospital_id}_non_iid.csv"

        self.csv_path = DATA_DIR / filename

        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"Hospital dataset not found: {self.csv_path}"
            )

        self.dataset = BreastCancerDataset(
            csv_path=self.csv_path,
            transform=get_train_transforms(),
        )

        self.sampler = create_specimen_balanced_sampler(
            self.dataset.data
        )

        self.train_loader = DataLoader(
            self.dataset,
            batch_size=BATCH_SIZE,
            sampler=self.sampler,
            num_workers=NUM_WORKERS,
            pin_memory=(self.device.type == "cuda"),
        )

        self.model = create_densenet121(
            num_classes=2,
            pretrained=False,
            dropout=0.3,
        ).to(self.device)

        self.criterion = torch.nn.CrossEntropyLoss()

        print(
            f"Hospital {self.hospital_id} initialized | "
            f"Partition: {self.partition} | "
            f"Images: {len(self.dataset)} | "
            f"Specimens: {self.dataset.data['specimen_id'].nunique()} | "
            f"Device: {self.device}"
        )

    def get_parameters(self, config):
        return get_model_parameters(self.model)

    def fit(self, parameters, config):

        set_model_parameters(self.model, parameters)

        local_epochs = int(config.get("local_epochs", 1))

        if local_epochs < 1:
            raise ValueError("local_epochs must be at least 1.")

        unfreeze_last_block(self.model)

        optimizer = torch.optim.AdamW(
            filter(
                lambda parameter: parameter.requires_grad,
                self.model.parameters(),
            ),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
        )

        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(self.device.type == "cuda"),
        )

        losses = []

        for epoch in range(local_epochs):

            loss = train_one_epoch(
                self.model,
                self.train_loader,
                optimizer,
                self.criterion,
                scaler,
                self.device,
            )

            losses.append(loss)

            print(
                f"Hospital {self.hospital_id} | "
                f"Local epoch {epoch + 1}/{local_epochs} | "
                f"Loss: {loss:.4f}"
            )

        return (
            get_model_parameters(self.model),
            len(self.dataset),
            {
                "hospital_id": self.hospital_id,
                "train_loss": float(np.mean(losses)),
                "local_epochs": local_epochs,
                "specimens": int(
                    self.dataset.data["specimen_id"].nunique()
                ),
            },
        )
