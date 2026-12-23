"""Federated learning logic shared by the Flower server/clients and the
in-process simulation used for cross-validation.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from app.config import get_settings, normalize_partition
from app.ml.checkpoints import save_checkpoint
from app.ml.models import (
    configure_stage,
    create_densenet121,
    get_device,
    load_arrays,
    state_to_arrays,
)
from app.ml.torch_dataset import make_eval_loader, make_train_loader
from app.ml.trainer import (
    BestModelTracker,
    checkpoint_metadata,
    make_optimizer,
    set_seed,
    stage_for_step,
    train_one_epoch,
    validate,
)
from app.ml.transforms import get_train_transforms


def round_config(server_round: int) -> dict:
    settings = get_settings()
    stage, learning_rate = stage_for_step(server_round)
    return {
        "server_round": server_round,
        "stage": stage,
        "learning_rate": learning_rate,
        "local_epochs": settings.local_epochs,
        "proximal_mu": settings.fedprox_mu,
    }


def initial_arrays(seed: int, pretrained: bool = True) -> list[np.ndarray]:
    """ImageNet backbone plus a seeded random classifier head."""
    set_seed(seed)
    return state_to_arrays(create_densenet121(pretrained=pretrained))


def fedavg(results: list[tuple[list[np.ndarray], int]]) -> list[np.ndarray]:
    """Weighted average of client parameters; weights are specimen counts."""
    total = sum(weight for _, weight in results)
    if total <= 0:
        raise ValueError("Cannot aggregate updates with zero total weight.")
    averaged = []
    for layers in zip(*(arrays for arrays, _ in results)):
        if np.issubdtype(layers[0].dtype, np.integer):
            # BatchNorm step counters: averaging is meaningless; keep the max.
            averaged.append(np.max(np.stack(layers), axis=0))
            continue
        averaged.append(
            sum(layer.astype(np.float64) * weight for layer, (_, weight) in zip(layers, results))
            .__truediv__(total)
            .astype(layers[0].dtype)
        )
    return averaged


def hospital_updates(results) -> list[dict]:
    """What each hospital sent back in one round (Flower fit results).

    Only model weights and a few scalar metrics travel to the server; the
    size of each update is recorded to make that visible.
    """
    updates = []
    for _, fit_res in results:
        metrics = dict(fit_res.metrics or {})
        updates.append({
            "hospital_id": int(metrics.pop("hospital_id", 0)),
            "hospital_name": str(metrics.pop("hospital_name", "")),
            "examples": int(fit_res.num_examples),
            "update_mb": round(sum(len(t) for t in fit_res.parameters.tensors) / 1e6, 2),
            **{k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
        })
    return sorted(updates, key=lambda update: update["hospital_id"])


class LocalTrainer:
    """One hospital's local training on its own partition."""

    def __init__(
        self,
        hospital_id: int,
        data,
        partition: str = "iid",
        device: torch.device | None = None,
        seed: int | None = None,
    ):
        settings = get_settings()
        self.hospital_id = int(hospital_id)
        self.partition = normalize_partition(partition)
        self.device = device or get_device()
        self.seed = settings.seed if seed is None else seed
        transform = get_train_transforms(
            hospital_id=self.hospital_id,
            stain_shift=self.partition == "feature_skew",
        )
        self.loader = make_train_loader(data, transform=transform, seed=self.seed + self.hospital_id)
        self.data = self.loader.dataset.data
        self.num_specimens = int(self.data["specimen_id"].nunique())
        self.model = create_densenet121(pretrained=False).to(self.device)

    def describe(self) -> str:
        return (
            f"Hospital {self.hospital_id} | partition={self.partition} | "
            f"patients={self.data['patient_id'].nunique() if 'patient_id' in self.data else '?'} | "
            f"specimens={self.num_specimens} | images={len(self.data)} | device={self.device}"
        )

    def fit(self, arrays: list[np.ndarray], config: dict) -> tuple[list[np.ndarray], int, dict]:
        load_arrays(self.model, arrays)
        configure_stage(self.model, config["stage"])
        optimizer = make_optimizer(self.model, float(config["learning_rate"]))
        mu = float(config.get("proximal_mu", 0.0))
        reference = (
            [p.detach().clone().float() for p in self.model.parameters() if p.requires_grad]
            if mu > 0 else None
        )

        losses = []
        for epoch in range(int(config["local_epochs"])):
            loss = train_one_epoch(
                self.model, self.loader, optimizer, self.device,
                proximal_mu=mu, global_parameters=reference,
            )
            losses.append(loss)
            print(
                f"Hospital {self.hospital_id} | round {config.get('server_round')} "
                f"[{config['stage']}] epoch {epoch + 1}: loss={loss:.4f}",
                flush=True,
            )

        return (
            state_to_arrays(self.model),
            self.num_specimens,
            {
                "hospital_id": self.hospital_id,
                "train_loss": float(np.mean(losses)),
                "specimens": self.num_specimens,
            },
        )


class GlobalEvaluator:
    """Validate the global model, track the best round and save checkpoints."""

    def __init__(
        self,
        validation_data,
        checkpoint_path: Path,
        device: torch.device | None = None,
        metadata: dict | None = None,
        mode: str = "federated",
    ):
        settings = get_settings()
        self.device = device or get_device()
        self.loader = make_eval_loader(validation_data)
        self.model = create_densenet121(pretrained=False).to(self.device)
        self.tracker = BestModelTracker(settings.selection_metric)
        self.checkpoint_path = Path(checkpoint_path)
        self.metadata = metadata or {}
        self.mode = mode
        self.history: list[dict] = []

    @property
    def last_checkpoint_path(self) -> Path:
        return self.checkpoint_path.with_name(
            self.checkpoint_path.stem + "_last" + self.checkpoint_path.suffix
        )

    def evaluate(self, server_round: int, arrays: list[np.ndarray], extra: dict | None = None) -> dict:
        load_arrays(self.model, arrays)
        metrics, _ = validate(self.model, self.loader, self.device)
        record = {
            "round": int(server_round),
            "accuracy": metrics["accuracy"],
            "sensitivity": metrics["sensitivity"],
            "recall": metrics["sensitivity"],
            "specificity": metrics["specificity"],
            "precision": metrics["precision"],
            "f1": metrics["f1"],
            "roc_auc": metrics["roc_auc"],
            "log_loss": metrics["log_loss"],
            "validation_loss": metrics["image_loss"],
            "selected_threshold": metrics["selected_threshold"],
            **(extra or {}),
        }
        self.history.append(record)

        if server_round > 0:
            metadata = checkpoint_metadata(
                self.mode, server_round, metrics,
                history=self.history, **self.metadata,
            )
            if self.tracker.update(server_round, metrics):
                save_checkpoint(self.checkpoint_path, self.model, **metadata, best=True)
                record["is_best"] = True
            save_checkpoint(self.last_checkpoint_path, self.model, **metadata, best=False)

        print(
            f"[global round {server_round}] log_loss={metrics['log_loss']:.4f} "
            f"auc={metrics['roc_auc']} sens={metrics['sensitivity']:.3f} "
            f"spec={metrics['specificity']} best_round={self.tracker.best_step}",
            flush=True,
        )
        return record


def run_simulation(
    train: pd.DataFrame,
    validation,
    partition: str,
    checkpoint_path: Path,
    seed: int,
    device: torch.device | None = None,
    pretrained: bool = True,
    metadata: dict | None = None,
    hospital_frames: dict[int, pd.DataFrame] | None = None,
) -> dict:
    """In-process FedAvg/FedProx with the same code paths as the Flower run."""
    from app.ml.partitions import partition_patients

    settings = get_settings()
    device = device or get_device()

    if hospital_frames is None:
        partitioned = partition_patients(train, partition, settings.num_hospitals, seed)
        hospital_frames = {
            hospital_id: partitioned[partitioned["hospital_id"] == hospital_id]
            for hospital_id in range(1, settings.num_hospitals + 1)
        }

    hospitals = [
        LocalTrainer(hospital_id, frame, partition, device=device, seed=seed)
        for hospital_id, frame in hospital_frames.items()
    ]
    for hospital in hospitals:
        print(hospital.describe(), flush=True)

    evaluator = GlobalEvaluator(
        validation, checkpoint_path, device=device, mode="federated",
        metadata={"partition": normalize_partition(partition), "seed": seed,
                  "aggregation": "FedProx" if settings.fedprox_mu > 0 else "FedAvg",
                  **(metadata or {})},
    )
    arrays = initial_arrays(seed, pretrained=pretrained)
    evaluator.evaluate(0, arrays)

    for server_round in range(1, settings.num_rounds + 1):
        config = round_config(server_round)
        results = [hospital.fit(arrays, config) for hospital in hospitals]
        arrays = fedavg([(updated, weight) for updated, weight, _ in results])
        train_loss = float(np.average(
            [metrics["train_loss"] for _, _, metrics in results],
            weights=[weight for _, weight, _ in results],
        ))
        evaluator.evaluate(server_round, arrays, {
            "participating_hospitals": len(results),
            "weighted_train_loss": train_loss,
        })

    return {
        "checkpoint": evaluator.checkpoint_path,
        "best_round": evaluator.tracker.best_step,
        "threshold": evaluator.tracker.best_metrics["selected_threshold"],
        "history": evaluator.history,
    }
