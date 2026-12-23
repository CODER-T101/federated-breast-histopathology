
from pathlib import Path
from opacus.accountants import RDPAccountant

import flwr as fl
import numpy as np
import torch

from app.ml.models import (
    create_dp_densenet121,
    freeze_backbone,
    get_device,
)
from app.ml.dp.specimen_groups import SpecimenGroups
from app.ml.dp.dp_trainer import train_dp


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

LEARNING_RATE = 0.0001
BATCH_SIZE = 8


def get_model_parameters(model):
    return [
        value.detach().cpu().numpy()
        for value in model.state_dict().values()
    ]


def set_model_parameters(model, parameters):
    state_dict = model.state_dict()

    if len(parameters) != len(state_dict):
        raise ValueError("Incorrect number of model parameters.")

    updated_state = {}

    for (name, old_value), new_value in zip(
        state_dict.items(), parameters
    ):
        tensor = torch.as_tensor(
            new_value,
            dtype=old_value.dtype,
            device=old_value.device,
        )

        if tensor.shape != old_value.shape:
            raise ValueError(f"Shape mismatch: {name}")

        updated_state[name] = tensor

    model.load_state_dict(updated_state, strict=True)


class DPHospitalClient(fl.client.NumPyClient):

    def __init__(self, hospital_id):
        self.hospital_id = int(hospital_id)
        self.device = get_device()

        csv_path = DATA_DIR / f"hospital_{self.hospital_id}.csv"

        if not csv_path.exists():
            raise FileNotFoundError(csv_path)

        self.specimen_groups = SpecimenGroups(csv_path)
        self.accountant = RDPAccountant()

        self.model = create_dp_densenet121(
            num_classes=2,
            pretrained=False,
            dropout=0.3,
        ).to(self.device)

        freeze_backbone(self.model)

        print(
            f"DP Hospital {self.hospital_id} initialized | "
            f"Dataset: {self.specimen_groups.summary()} | "
            f"Device: {self.device}"
        )

    def get_parameters(self, config):
        return get_model_parameters(self.model)

    def fit(self, parameters, config):

        set_model_parameters(self.model, parameters)

        result = train_dp(
            model=self.model,
            specimen_groups=self.specimen_groups,
            device=self.device,
            epochs=int(config.get("local_epochs", 1)),
            sample_rate=float(config.get("sample_rate", 0.1)),
            noise_multiplier=float(
                config.get("noise_multiplier", 1.0)
            ),
            max_grad_norm=float(
                config.get("max_grad_norm", 1.0)
            ),
            learning_rate=LEARNING_RATE,
            accountant=self.accountant,
            batch_size=BATCH_SIZE,
            delta=float(config.get("delta", 1e-5)),
        )

        print(
            f"DP Hospital {self.hospital_id} | "
            f"Epsilon (experimental): {result['epsilon']:.4f}"
        )

        return (
            get_model_parameters(self.model),
            len(self.specimen_groups),
            {
                "hospital_id": self.hospital_id,
                "specimens": len(self.specimen_groups),
                "epsilon": float(result["epsilon"]),
                "delta": float(result["delta"]),
                "mean_clipped_gradient_norm": float(
                    np.mean([
                        item["mean_clipped_gradient_norm"]
                        for item in result["history"]
                    ])
                ),
            },
        )
