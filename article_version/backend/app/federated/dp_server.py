
from pathlib import Path

import flwr as fl
import numpy as np
import torch

from flwr.common import (
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server import ServerConfig, start_server
from flwr.server.strategy import FedAvg

from app.ml.models import create_dp_densenet121, get_device
from app.ml.torch_dataset import BreastCancerDataset
from app.ml.transforms import get_evaluation_transforms
from app.ml.trainer import evaluate_specimens, VALIDATION_CSV, BATCH_SIZE
from torch.utils.data import DataLoader


NUM_HOSPITALS = 3
NUM_ROUNDS = 5
LOCAL_EPOCHS = 1

SERVER_ADDRESS = "0.0.0.0:8081"

SAMPLE_RATE = 0.1
NOISE_MULTIPLIER = 1.0
MAX_GRAD_NORM = 1.0
DELTA = 1e-5


def get_parameters(model):
    return [
        tensor.detach().cpu().numpy()
        for tensor in model.state_dict().values()
    ]


def load_parameters(model, parameters):
    state_dict = model.state_dict()

    if len(parameters) != len(state_dict):
        raise ValueError("Model parameter count mismatch.")

    updated_state = {}

    for (name, old_tensor), array in zip(
        state_dict.items(), parameters
    ):
        tensor = torch.as_tensor(
            array,
            dtype=old_tensor.dtype,
            device=old_tensor.device,
        )

        if tensor.shape != old_tensor.shape:
            raise ValueError(f"Shape mismatch: {name}")

        updated_state[name] = tensor

    model.load_state_dict(updated_state, strict=True)


def create_initial_parameters():
    model = create_dp_densenet121(
        num_classes=2,
        pretrained=True,
        dropout=0.3,
    )

    return ndarrays_to_parameters(get_parameters(model))


def create_validation_loader():
    dataset = BreastCancerDataset(
        csv_path=VALIDATION_CSV,
        transform=get_evaluation_transforms(),
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def evaluate_global_model(server_round, parameters, config):
    device = get_device()

    model = create_dp_densenet121(
        num_classes=2,
        pretrained=False,
        dropout=0.3,
    ).to(device)

    load_parameters(model, parameters)
    model.eval()

    validation_loader = create_validation_loader()

    metrics = evaluate_specimens(
        model,
        validation_loader,
        device,
    )

    print(f"\n========== DP GLOBAL VALIDATION: ROUND {server_round} ==========")
    print(f"Specimens: {metrics['specimens']}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1: {metrics['f1']:.4f}")
    print(f"ROC-AUC: {metrics['roc_auc']}")

    return None, {
        "accuracy": float(metrics["accuracy"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "roc_auc": float(metrics["roc_auc"]),
    }


def configure_fit(server_round):
    return {
        "local_epochs": LOCAL_EPOCHS,
        "sample_rate": SAMPLE_RATE,
        "noise_multiplier": NOISE_MULTIPLIER,
        "max_grad_norm": MAX_GRAD_NORM,
        "delta": DELTA,
    }


def aggregate_fit_metrics(results):
    if not results:
        return {}

    return {
        "participating_hospitals": len(results),
        "mean_clipped_gradient_norm": float(
            np.mean([
                metrics["mean_clipped_gradient_norm"]
                for _, metrics in results
            ])
        ),
        "mean_experimental_epsilon": float(
            np.mean([
                metrics["epsilon"]
                for _, metrics in results
            ])
        ),
    }


class DPFedAvg(FedAvg):

    def aggregate_fit(self, server_round, results, failures):
        parameters, metrics = super().aggregate_fit(
            server_round,
            results,
            failures,
        )

        if parameters is None:
            print(f"DP Round {server_round}: no model aggregated.")
            return parameters, metrics

        arrays = parameters_to_ndarrays(parameters)

        model = create_dp_densenet121(
            num_classes=2,
            pretrained=False,
            dropout=0.3,
        )

        load_parameters(model, arrays)

        checkpoint_dir = (
            Path(__file__).resolve().parents[3]
            / "artifacts"
            / "checkpoints"
        )
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_path = (
            checkpoint_dir / "dp_federated_densenet121.pth"
        )

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "round": server_round,
                "architecture": "DenseNet121-GroupNorm",
                "num_classes": 2,
                "aggregation": "FedAvg",
                "privacy_unit": "specimen",
                "sample_rate": SAMPLE_RATE,
                "noise_multiplier": NOISE_MULTIPLIER,
                "max_grad_norm": MAX_GRAD_NORM,
                "delta": DELTA,
                "fit_metrics": metrics,
            },
            checkpoint_path,
        )

        print(f"DP checkpoint saved: {checkpoint_path}")

        return parameters, metrics


def main():
    print("Initializing DP federated server...")
    print("Hospitals:", NUM_HOSPITALS)
    print("Rounds:", NUM_ROUNDS)
    print("Local epochs:", LOCAL_EPOCHS)
    print("Sample rate:", SAMPLE_RATE)
    print("Noise multiplier:", NOISE_MULTIPLIER)
    print("Maximum gradient norm:", MAX_GRAD_NORM)
    print("Server address:", SERVER_ADDRESS)

    strategy = DPFedAvg(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=NUM_HOSPITALS,
        min_evaluate_clients=0,
        min_available_clients=NUM_HOSPITALS,
        initial_parameters=create_initial_parameters(),
        evaluate_fn=evaluate_global_model,
        on_fit_config_fn=configure_fit,
        fit_metrics_aggregation_fn=aggregate_fit_metrics,
        accept_failures=False,
    )

    history = start_server(
        server_address=SERVER_ADDRESS,
        config=ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
    )

    print("\nDP federated training completed.")
    print("Validation history:", history.metrics_centralized)


if __name__ == "__main__":
    main()
