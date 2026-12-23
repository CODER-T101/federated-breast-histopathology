"""Training utilities shared by centralized and federated training, and the
centralized baseline.

Both modes follow the same schedule (see ``stage_for_step``): the first
``warmup_rounds`` epochs/rounds train only the classifier head, the rest
fine-tune DenseBlock4 + the head. Both keep the checkpoint with the best
validation ``selection_metric`` and pick the decision threshold on
validation, so their test results are directly comparable.

Run the centralized baseline on the default holdout split:
    python -m app.ml.trainer
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from app.config import get_settings
from app.ml.checkpoints import save_checkpoint, write_json
from app.ml.evaluation import compute_metrics, is_better, predict_specimens, select_threshold
from app.ml.models import (
    configure_stage,
    create_densenet121,
    get_device,
    set_frozen_batchnorm_eval,
)
from app.ml.torch_dataset import make_eval_loader, make_train_loader


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def stage_for_step(step: int) -> tuple[str, float]:
    """Training stage and learning rate for 1-based epoch/round ``step``."""
    settings = get_settings()
    if step <= settings.warmup_rounds:
        return "head", settings.head_learning_rate
    return "finetune", settings.finetune_learning_rate


def make_optimizer(model: nn.Module, learning_rate: float) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        weight_decay=get_settings().weight_decay,
    )


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    proximal_mu: float = 0.0,
    global_parameters: list[torch.Tensor] | None = None,
) -> float:
    """One pass over ``loader``. With ``proximal_mu > 0`` this is FedProx."""
    model.train()
    set_frozen_batchnorm_eval(model)
    criterion = nn.CrossEntropyLoss()
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]

    if proximal_mu > 0 and global_parameters is None:
        raise ValueError("FedProx needs the global parameters.")

    running_loss = 0.0
    seen = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            loss = criterion(model(images), labels)

        if proximal_mu > 0:
            proximal = sum(
                (local.float() - reference).pow(2).sum()
                for local, reference in zip(trainable, global_parameters)
            )
            loss = loss + proximal_mu / 2 * proximal

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)
        seen += images.size(0)

    return running_loss / max(seen, 1)


def validate(model: nn.Module, loader, device: torch.device) -> tuple[dict, pd.DataFrame]:
    """Validation metrics at 0.5 plus the threshold chosen for target sensitivity."""
    settings = get_settings()
    predictions, image_loss = predict_specimens(model, loader, device)
    threshold = select_threshold(
        predictions["label_id"],
        predictions["malignant_probability"],
        settings.threshold_strategy,
        settings.target_sensitivity,
        settings.fixed_threshold,
    )
    metrics = compute_metrics(predictions["label_id"], predictions["malignant_probability"], 0.5)
    metrics["image_loss"] = image_loss
    metrics["selected_threshold"] = threshold
    metrics["metrics_at_selected_threshold"] = compute_metrics(
        predictions["label_id"], predictions["malignant_probability"], threshold
    )
    return metrics, predictions


@dataclass
class BestModelTracker:
    """Remember the step with the best validation ``metric``."""

    metric: str
    best_value: float | None = None
    best_step: int | None = None
    best_metrics: dict = field(default_factory=dict)

    def update(self, step: int, metrics: dict) -> bool:
        value = metrics.get(self.metric)
        if not is_better(self.metric, value, self.best_value):
            return False
        self.best_value = value
        self.best_step = step
        self.best_metrics = metrics
        return True


def checkpoint_metadata(mode: str, step: int, metrics: dict, **extra) -> dict:
    settings = get_settings()
    return {
        "architecture": "DenseNet121",
        "num_classes": 2,
        "mode": mode,
        "round": step,
        "selection_metric": settings.selection_metric,
        "validation_metrics": metrics,
        "threshold": metrics["selected_threshold"],
        "threshold_strategy": settings.threshold_strategy,
        "target_sensitivity": settings.target_sensitivity,
        "split_version": settings.split_version,
        "eval_crops": settings.eval_crops,
        **extra,
    }


def train_centralized(
    train_data,
    validation_data,
    checkpoint_path: Path,
    seed: int,
    device: torch.device | None = None,
    pretrained: bool = True,
    extra_metadata: dict | None = None,
) -> dict:
    """Train with the shared schedule; save the best-validation checkpoint."""
    settings = get_settings()
    device = device or get_device()
    set_seed(seed)

    train_loader = make_train_loader(train_data, seed=seed)
    validation_loader = make_eval_loader(validation_data)
    model = create_densenet121(pretrained=pretrained).to(device)
    tracker = BestModelTracker(settings.selection_metric)
    history = []
    current_stage = None
    optimizer = None
    total_epochs = settings.num_rounds * settings.local_epochs

    for epoch in range(1, total_epochs + 1):
        # Map epochs onto the same head/fine-tune boundary as federated rounds.
        stage, learning_rate = stage_for_step((epoch - 1) // settings.local_epochs + 1)
        if stage != current_stage:
            configure_stage(model, stage)
            optimizer = make_optimizer(model, learning_rate)
            current_stage = stage

        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        metrics, _ = validate(model, validation_loader, device)
        record = {"epoch": epoch, "stage": stage, "train_loss": train_loss, **_flat(metrics)}
        history.append(record)
        print(
            f"Epoch {epoch}/{total_epochs} [{stage}] loss={train_loss:.4f} "
            f"val_{settings.selection_metric}={metrics[settings.selection_metric]:.4f} "
            f"val_auc={metrics['roc_auc']}"
        )

        if tracker.update(epoch, metrics):
            save_checkpoint(
                checkpoint_path,
                model,
                **checkpoint_metadata(
                    "centralized", epoch, metrics,
                    seed=seed, history=history, **(extra_metadata or {}),
                ),
            )

    return {
        "checkpoint": checkpoint_path,
        "best_epoch": tracker.best_step,
        "threshold": tracker.best_metrics["selected_threshold"],
        "history": history,
    }


def _flat(metrics: dict) -> dict:
    return {
        f"validation_{key}": value
        for key, value in metrics.items()
        if not isinstance(value, (dict, list))
    }


def main() -> None:
    settings = get_settings()
    checkpoint = settings.checkpoints_dir / "centralized_densenet121.pth"
    result = train_centralized(
        settings.split_csv("train"),
        settings.split_csv("validation"),
        checkpoint,
        seed=settings.seed,
        extra_metadata={"fold": settings.holdout_fold},
    )
    pd.DataFrame(result["history"]).to_csv(
        settings.metrics_dir / "centralized_training_history.csv", index=False
    )
    write_json(settings.metrics_dir / "centralized_training_summary.json", {
        k: v for k, v in result.items() if k != "history"
    })
    print(f"\nBest epoch {result['best_epoch']} saved to {checkpoint}")
    print("Evaluate it on the test split with: python -m app.ml.evaluate "
          f"--checkpoint {checkpoint}")


if __name__ == "__main__":
    main()
