import os
from pathlib import Path

import torch
import torch.nn.functional as F
import flwr as fl

from torch.utils.data import DataLoader

from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import ServerConfig, start_server
from flwr.server.strategy import FedAvg

from app.ml.models import create_densenet121, get_device
from app.ml.torch_dataset import BreastCancerDataset
from app.ml.transforms import get_evaluation_transforms
from app.ml.trainer import evaluate_specimens, VALIDATION_CSV, BATCH_SIZE
from app.training.progress import initialize_progress, record_round, update_progress


NUM_HOSPITALS = 3
NUM_ROUNDS = 5
LOCAL_EPOCHS = 1
SERVER_ADDRESS = "127.0.0.1:8080"
LAST_PARTICIPATING_HOSPITALS = 0


def create_initial_parameters():
    model = create_densenet121(
        num_classes=2,
        pretrained=True,
        dropout=0.3,
    )

    parameters = [
        tensor.detach().cpu().numpy()
        for tensor in model.state_dict().values()
    ]

    return ndarrays_to_parameters(parameters)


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
    update_progress("validating", current_round=server_round)
    device = get_device()

    model = create_densenet121(
        num_classes=2,
        pretrained=False,
        dropout=0.3,
    ).to(device)

    state_dict = model.state_dict()

    if len(parameters) != len(state_dict):
        raise ValueError("Global model parameter count mismatch.")

    updated_state = {}

    for (name, old_tensor), new_array in zip(
        state_dict.items(), parameters
    ):
        tensor = torch.as_tensor(
            new_array,
            dtype=old_tensor.dtype,
            device=device,
        )

        if tensor.shape != old_tensor.shape:
            raise ValueError(f"Global parameter shape mismatch: {name}")

        updated_state[name] = tensor

    model.load_state_dict(updated_state, strict=True)
    model.eval()

    validation_loader = create_validation_loader()

    total_loss = 0.0
    total_images = 0

    with torch.inference_mode():
        for batch in validation_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda"),
            ):
                outputs = model(images)
                loss = F.cross_entropy(outputs, labels)

            total_loss += loss.item() * images.size(0)
            total_images += images.size(0)

    validation_loss = total_loss / total_images

    metrics = evaluate_specimens(
        model,
        validation_loader,
        device,
    )

    print(f"\n========== GLOBAL VALIDATION: ROUND {server_round} ==========")
    print(f"Validation loss: {validation_loss:.4f}")
    print(f"Specimens: {metrics['specimens']}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1: {metrics['f1']:.4f}")
    print(f"ROC-AUC: {metrics['roc_auc']}")

    round_record = {
        "round": int(server_round),
        "accuracy": float(metrics["accuracy"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "roc_auc": float(metrics["roc_auc"]),
        "validation_loss": float(validation_loss),
        "participating_hospitals": int(LAST_PARTICIPATING_HOSPITALS),
    }
    record_round(round_record)
    update_progress("round_completed", current_round=server_round, latest_metrics=round_record)

    return validation_loss, {
        "accuracy": float(metrics["accuracy"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "f1": float(metrics["f1"]),
        "roc_auc": float(metrics["roc_auc"]),
    }


def configure_fit(server_round):
    return {
        "local_epochs": LOCAL_EPOCHS,
    }


def aggregate_fit_metrics(results):
    global LAST_PARTICIPATING_HOSPITALS
    LAST_PARTICIPATING_HOSPITALS = len(results)
    total_examples = sum(
        num_examples for num_examples, _ in results
    )

    if total_examples == 0:
        return {}

    weighted_loss = sum(
        num_examples * metrics["train_loss"]
        for num_examples, metrics in results
    ) / total_examples

    return {
        "weighted_train_loss": float(weighted_loss),
        "participating_hospitals": len(results),
    }




class CheckpointFedAvg(FedAvg):
    """FedAvg strategy that saves the aggregated global model after each round."""

    def aggregate_fit(self, server_round, results, failures):
        parameters, metrics = super().aggregate_fit(
            server_round,
            results,
            failures,
        )

        if parameters is None:
            print(f"Round {server_round}: no model saved.")
            return parameters, metrics

        arrays = parameters_to_ndarrays(parameters)

        model = create_densenet121(
            num_classes=2,
            pretrained=False,
            dropout=0.3,
        )

        state_dict = model.state_dict()

        if len(arrays) != len(state_dict):
            raise ValueError("Aggregated model parameter count mismatch.")

        updated_state = {}

        for (name, old_tensor), array in zip(state_dict.items(), arrays):
            tensor = torch.as_tensor(
                array,
                dtype=old_tensor.dtype,
                device="cpu",
            )

            if tensor.shape != old_tensor.shape:
                raise ValueError(f"Parameter shape mismatch: {name}")

            updated_state[name] = tensor

        model.load_state_dict(updated_state, strict=True)

        configured_checkpoint = os.environ.get(
            "FBCA_CHECKPOINT_PATH"
        )

        if configured_checkpoint:
            checkpoint_path = Path(configured_checkpoint)
        else:
            # Preserve the original destination for unmanaged runs.
            checkpoint_path = (
                Path(__file__).resolve().parents[3]
                / "artifacts"
                / "checkpoints"
                / "federated_densenet121.pth"
            )

        checkpoint_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "round": server_round,
                "architecture": "DenseNet121",
                "num_classes": 2,
                "aggregation": "FedAvg",
                "fit_metrics": metrics,
            },
            checkpoint_path,
        )

        print(
            f"Global checkpoint saved after round {server_round}: "
            f"{checkpoint_path}"
        )

        return parameters, metrics


def main():
    print("Initializing federated learning server...")
    print(f"Hospitals: {NUM_HOSPITALS}")
    print(f"Federated rounds: {NUM_ROUNDS}")
    print(f"Local epochs per round: {LOCAL_EPOCHS}")
    print(f"Server address: {SERVER_ADDRESS}")

    initialize_progress(
        NUM_ROUNDS,
        NUM_HOSPITALS,
        partition=os.environ.get("FBCA_PARTITION", "iid"),
    )

    strategy = CheckpointFedAvg(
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

    print("\nFederated training completed.")
    print("Loss history:", history.losses_distributed)
    print("Centralized validation metrics:", history.metrics_centralized)


if __name__ == "__main__":
    main()

