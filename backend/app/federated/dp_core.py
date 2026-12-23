"""Differentially private federated training (patient-level DP-SGD on the head).

Shared by the Flower DP server/clients and the cross-validation simulation.

Guarantee: each hospital's released model updates are (epsilon, delta)-DP
with respect to adding or removing one of its patients (all of that
patient's slides and images), with epsilon <= ``dp_target_epsilon`` over the
whole run. Hospitals hold disjoint patients, so the same bound covers every
patient in the federation (parallel composition). It holds even against the
coordinator, because the noise is added at the hospital.

What keeps it true:
* the hospital, not the server, owns the budget: it computes the epsilon a
  round would bring it to, with its own accountant and its own delta, and
  refuses the round if that exceeds its target (``PrivacyBudgetExceeded``);
* everything a hospital sends is either DP (the noisy model) or independent
  of its data (epsilon, delta, round number). Patient counts and clipping
  statistics stay local, and FedAvg weights every hospital equally;
* the frozen ImageNet backbone is public, its BatchNorm is in eval mode, so
  each image's features depend only on that image.

Not covered: the coordinator's own validation patients (used to monitor
rounds and pick the best one), hyperparameters chosen by looking at results,
and repeated runs on the same patients, whose epsilons add up.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from opacus.accountants import RDPAccountant

from app.config import get_settings, normalize_partition
from app.federated.core import GlobalEvaluator, fedavg, initial_arrays
from app.ml.dp.dp_trainer import calibrate_noise_multiplier, steps_per_epoch, train_dp_head
from app.ml.dp.features import backbone_fingerprint, extract_unit_features
from app.ml.models import create_densenet121, freeze_backbone, get_device, load_arrays, state_to_arrays
from app.ml.torch_dataset import read_split
from app.ml.transforms import get_evaluation_transforms


def dp_plan() -> dict:
    """Privacy parameters shared by every hospital for the whole run."""
    settings = get_settings()
    local_steps = settings.dp_local_epochs * steps_per_epoch(settings.dp_sample_rate)
    total_steps = settings.dp_rounds * local_steps
    return {
        "sample_rate": settings.dp_sample_rate,
        "local_steps": local_steps,
        "total_steps": total_steps,
        "max_grad_norm": settings.dp_max_grad_norm,
        "delta": settings.dp_delta,
        "target_epsilon": settings.dp_target_epsilon,
        "noise_multiplier": calibrate_noise_multiplier(
            settings.dp_target_epsilon, settings.dp_delta, settings.dp_sample_rate, total_steps
        ),
        "learning_rate": settings.dp_learning_rate,
        "privacy_unit": "patient",
    }


def dp_round_config(server_round: int, plan: dict | None = None) -> dict:
    plan = plan or dp_plan()
    return {
        "server_round": server_round,
        "steps": plan["local_steps"],
        "sample_rate": plan["sample_rate"],
        "noise_multiplier": plan["noise_multiplier"],
        "max_grad_norm": plan["max_grad_norm"],
        "learning_rate": plan["learning_rate"],
        "delta": plan["delta"],
    }


class PrivacyBudgetExceeded(RuntimeError):
    """A round would take the hospital past its own privacy budget."""


def projected_epsilon(accountant: RDPAccountant, noise_multiplier: float, sample_rate: float,
                      steps: int, delta: float) -> float:
    """Epsilon the accountant would report after ``steps`` more DP-SGD steps."""
    if noise_multiplier <= 0:
        return float("inf")
    projection = RDPAccountant()
    projection.history = list(accountant.history) + [(noise_multiplier, sample_rate, steps)]
    return float(projection.get_epsilon(delta=delta))


class DPLocalTrainer:
    def __init__(self, hospital_id: int, data, partition: str = "iid", device: torch.device | None = None):
        self.hospital_id = int(hospital_id)
        self.partition = normalize_partition(partition)
        self.device = device or get_device()
        self.data = read_split(data)
        if "patient_id" not in self.data.columns:
            raise ValueError("DP training needs a patient_id column (rerun app.ml.split_dataset).")
        self.model = create_densenet121(pretrained=False).to(self.device)
        freeze_backbone(self.model)
        self.accountant = RDPAccountant()
        self.units: list[dict] | None = None
        self._fingerprint: str | None = None

    def describe(self) -> str:
        return (
            f"DP hospital {self.hospital_id} | partition={self.partition} | "
            f"patients={self.data['patient_id'].nunique()} | images={len(self.data)} | "
            f"device={self.device}"
        )

    def _ensure_features(self) -> None:
        fingerprint = backbone_fingerprint(self.model)
        if self.units is not None and fingerprint == self._fingerprint:
            return
        transform = get_evaluation_transforms(
            hospital_id=self.hospital_id, stain_shift=self.partition == "feature_skew"
        )
        print(f"DP hospital {self.hospital_id}: extracting backbone features...", flush=True)
        self.units = extract_unit_features(self.model, self.data, self.device, transform=transform)
        self._fingerprint = fingerprint

    def check_budget(self, config: dict) -> float:
        """Refuse a round that would exceed this hospital's own budget.

        The server proposes the noise, sampling rate and steps; the hospital
        decides with its own accountant, delta and target epsilon.
        """
        settings = get_settings()
        epsilon = projected_epsilon(
            self.accountant, float(config["noise_multiplier"]), float(config["sample_rate"]),
            int(config["steps"]), settings.dp_delta,
        )
        if epsilon > settings.dp_target_epsilon * (1 + 1e-6):
            raise PrivacyBudgetExceeded(
                f"Hospital {self.hospital_id} refuses round {config.get('server_round')}: it would "
                f"reach epsilon={epsilon:.3f}, above its budget of {settings.dp_target_epsilon} "
                f"(delta={settings.dp_delta}). Spent so far: {self.epsilon_spent():.3f}."
            )
        return epsilon

    def epsilon_spent(self) -> float:
        if not self.accountant.history:
            return 0.0
        return float(self.accountant.get_epsilon(delta=get_settings().dp_delta))

    def fit(self, arrays: list[np.ndarray], config: dict) -> tuple[list[np.ndarray], int, dict]:
        settings = get_settings()
        self.check_budget(config)
        load_arrays(self.model, arrays)
        self._ensure_features()
        result = train_dp_head(
            self.model.classifier,
            self.units,
            self.device,
            steps=int(config["steps"]),
            sample_rate=float(config["sample_rate"]),
            noise_multiplier=float(config["noise_multiplier"]),
            max_grad_norm=float(config["max_grad_norm"]),
            learning_rate=float(config["learning_rate"]),
            delta=settings.dp_delta,
            accountant=self.accountant,
        )
        # Clipping statistics depend on the patients, so they are only
        # printed in the hospital's own log, never sent.
        print(
            f"DP hospital {self.hospital_id} | round {config.get('server_round')} | "
            f"epsilon={result['epsilon']:.3f} of {settings.dp_target_epsilon} "
            f"(delta={result['delta']}) | sigma={result['noise_multiplier']:.3f} | "
            f"local only: clipped={result['clipped_fraction']:.2f}",
            flush=True,
        )
        # Only data-independent values leave the hospital. The example count
        # is 1 so FedAvg weights hospitals equally: the true patient count
        # would leak whether a patient is in the data.
        return (
            state_to_arrays(self.model),
            1,
            {
                "hospital_id": self.hospital_id,
                "epsilon": result["epsilon"],
                "delta": result["delta"],
                "target_epsilon": float(settings.dp_target_epsilon),
            },
        )


def run_dp_simulation(
    train: pd.DataFrame,
    validation,
    partition: str,
    checkpoint_path: Path,
    seed: int,
    device: torch.device | None = None,
    pretrained: bool = True,
    metadata: dict | None = None,
) -> dict:
    from app.ml.partitions import partition_patients

    settings = get_settings()
    device = device or get_device()
    plan = dp_plan()
    partitioned = partition_patients(train, partition, settings.num_hospitals, seed)
    hospitals = [
        DPLocalTrainer(hospital_id, partitioned[partitioned["hospital_id"] == hospital_id], partition, device)
        for hospital_id in range(1, settings.num_hospitals + 1)
    ]
    for hospital in hospitals:
        print(hospital.describe(), flush=True)

    evaluator = GlobalEvaluator(
        validation, checkpoint_path, device=device, mode="dp_federated",
        metadata={"partition": normalize_partition(partition), "seed": seed,
                  "aggregation": "FedAvg", "privacy": plan, **(metadata or {})},
    )
    arrays = initial_arrays(seed, pretrained=pretrained)
    evaluator.evaluate(0, arrays)
    epsilon = 0.0

    for server_round in range(1, settings.dp_rounds + 1):
        config = dp_round_config(server_round, plan)
        results = [hospital.fit(arrays, config) for hospital in hospitals]
        arrays = fedavg([(updated, 1) for updated, _, _ in results])  # equal weights, as in Flower
        epsilon = max(metrics["epsilon"] for _, _, metrics in results)
        evaluator.evaluate(server_round, arrays, {
            "participating_hospitals": len(results),
            "max_epsilon": epsilon,
        })

    return {
        "checkpoint": evaluator.checkpoint_path,
        "best_round": evaluator.tracker.best_step,
        "threshold": evaluator.tracker.best_metrics["selected_threshold"],
        "history": evaluator.history,
        "epsilon": epsilon,
        "privacy": plan,
    }
