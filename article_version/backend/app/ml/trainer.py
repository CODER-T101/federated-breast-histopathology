
from pathlib import Path
import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from app.ml.models import (
    create_densenet121,
    freeze_backbone,
    unfreeze_last_block,
    get_device,
)

from app.ml.torch_dataset import create_dataloaders


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
CHECKPOINT_DIR = ARTIFACT_DIR / "checkpoints"
METRICS_DIR = ARTIFACT_DIR / "metrics"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)


TRAIN_CSV = DATA_DIR / "train.csv"
VALIDATION_CSV = DATA_DIR / "validation.csv"
TEST_CSV = DATA_DIR / "test.csv"


BATCH_SIZE = 8
NUM_WORKERS = 0

STAGE1_EPOCHS = 3
STAGE2_EPOCHS = 10

STAGE1_LR = 0.001
STAGE2_LR = 0.0001

WEIGHT_DECAY = 0.0001

EARLY_STOPPING_PATIENCE = 4

SEED = 42

DEVICE = get_device()


# ==========================================
# REPRODUCIBILITY
# ==========================================

def set_seed(seed=SEED):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================
# SPECIMEN-LEVEL EVALUATION
# ==========================================

@torch.no_grad()
def evaluate_specimens(model, data_loader, device):

    model.eval()

    specimen_predictions = {}

    for batch in data_loader:

        images = batch["image"].to(
            device,
            non_blocking=True,
        )

        labels = batch["label"].cpu().numpy()
        specimen_ids = batch["specimen_id"]

        with torch.amp.autocast(
            device_type=device.type,
            enabled=(device.type == "cuda"),
        ):

            logits = model(images)

        probabilities = torch.softmax(
            logits.float(),
            dim=1,
        ).cpu().numpy()

        for specimen_id, label, probability in zip(
            specimen_ids,
            labels,
            probabilities,
        ):

            if specimen_id not in specimen_predictions:

                specimen_predictions[specimen_id] = {
                    "labels": [],
                    "probabilities": [],
                }

            specimen_predictions[specimen_id]["labels"].append(
                int(label)
            )

            specimen_predictions[specimen_id]["probabilities"].append(
                probability
            )

    y_true = []
    y_prob = []

    for specimen_id, result in specimen_predictions.items():

        labels = result["labels"]

        # Every image belonging to a specimen
        # must have the same class label.
        if len(set(labels)) != 1:
            raise ValueError(
                f"Inconsistent labels for specimen: {specimen_id}"
            )

        # Average image probabilities to obtain
        # one prediction per specimen.
        mean_probability = np.mean(
            result["probabilities"],
            axis=0,
        )

        y_true.append(labels[0])
        y_prob.append(mean_probability)

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    y_pred = np.argmax(y_prob, axis=1)

    metrics = {
        "specimens": len(y_true),

        "accuracy": accuracy_score(
            y_true,
            y_pred,
        ),

        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0,
        ),

        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0,
        ),

        "f1": f1_score(
            y_true,
            y_pred,
            zero_division=0,
        ),

        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        ).tolist(),
    }

    # ROC-AUC requires both classes to be present.
    if len(np.unique(y_true)) == 2:

        metrics["roc_auc"] = roc_auc_score(
            y_true,
            y_prob[:, 1],
        )

    else:
        metrics["roc_auc"] = None

    return metrics


# ==========================================
# CONFIGURATION CHECK
# ==========================================

def validate_configuration():

    required_files = [
        TRAIN_CSV,
        VALIDATION_CSV,
        TEST_CSV,
    ]

    for file_path in required_files:

        if not file_path.exists():
            raise FileNotFoundError(
                f"Required dataset file not found: {file_path}"
            )

    print("Training configuration verified.")
    print("Device:", DEVICE)

    if DEVICE.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

        print(
            "GPU memory:",
            round(
                torch.cuda.get_device_properties(0).total_memory
                / (1024 ** 3),
                2,
            ),
            "GB",
        )


# ==========================================
# TRAINING UTILITIES
# ==========================================

def set_frozen_batchnorm_eval(model):
    """
    Prevent frozen BatchNorm layers from updating
    running statistics during training.
    """

    for module in model.modules():

        if isinstance(
            module,
            nn.modules.batchnorm._BatchNorm,
        ):

            if not any(
                parameter.requires_grad
                for parameter in module.parameters()
            ):
                module.eval()


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    scaler,
    device,
):
    model.train()

    # Keep frozen BatchNorm layers in evaluation mode.
    set_frozen_batchnorm_eval(model)

    running_loss = 0.0
    total_samples = 0

    amp_enabled = device.type == "cuda"

    for batch in loader:

        images = batch["image"].to(
            device,
            non_blocking=True,
        )

        labels = batch["label"].to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):

            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        scaler.step(optimizer)
        scaler.update()

        batch_size = images.size(0)

        running_loss += loss.item() * batch_size
        total_samples += batch_size

    return running_loss / total_samples


# ==========================================
# CHECKPOINT MANAGEMENT
# ==========================================

BEST_CHECKPOINT = CHECKPOINT_DIR / "best_densenet121.pth"

def save_checkpoint(
    model,
    optimizer,
    stage,
    epoch,
    best_f1,
    history,
):

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "stage": stage,
        "epoch": epoch,
        "best_f1": best_f1,
        "history": history,
        "seed": SEED,
    }

    torch.save(
        checkpoint,
        BEST_CHECKPOINT,
    )


# ==========================================
# COMPLETE TRAINING PIPELINE
# ==========================================

def train_model():

    set_seed()

    validate_configuration()

    print("\nLoading datasets...")

    train_loader, validation_loader, test_loader = (
        create_dataloaders(
            train_csv=TRAIN_CSV,
            validation_csv=VALIDATION_CSV,
            test_csv=TEST_CSV,
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
        )
    )

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(validation_loader))

    print("\nCreating DenseNet121...")

    model = create_densenet121(
        num_classes=2,
        pretrained=True,
        dropout=0.3,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(DEVICE.type == "cuda"),
    )

    history = []

    best_f1 = -1.0

    # ======================================
    # STAGE 1: TRAIN CLASSIFIER
    # ======================================

    print("\n========== STAGE 1 ==========")
    print("Training classifier only")

    freeze_backbone(model)

    optimizer = torch.optim.AdamW(
        filter(
            lambda p: p.requires_grad,
            model.parameters(),
        ),
        lr=STAGE1_LR,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
    )

    stage1_best = -1.0
    stage1_wait = 0

    for epoch in range(1, STAGE1_EPOCHS + 1):

        print(f"\nStage 1 | Epoch {epoch}/{STAGE1_EPOCHS}")

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            scaler,
            DEVICE,
        )

        validation_metrics = evaluate_specimens(
            model,
            validation_loader,
            DEVICE,
        )

        val_f1 = validation_metrics["f1"]

        scheduler.step(val_f1)

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Training loss: {train_loss:.4f}")
        print(f"Validation F1: {val_f1:.4f}")
        print(f"Validation accuracy: {validation_metrics['accuracy']:.4f}")
        print(f"Validation recall: {validation_metrics['recall']:.4f}")
        print(f"Validation AUC: {validation_metrics['roc_auc']}")
        print(f"Learning rate: {current_lr:.7f}")

        history.append({
            "stage": 1,
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_f1": val_f1,
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_precision": validation_metrics["precision"],
            "validation_recall": validation_metrics["recall"],
            "validation_auc": validation_metrics["roc_auc"],
            "learning_rate": current_lr,
        })

        if val_f1 > stage1_best:

            stage1_best = val_f1
            stage1_wait = 0

            if val_f1 > best_f1:

                best_f1 = val_f1

                save_checkpoint(
                    model,
                    optimizer,
                    stage=1,
                    epoch=epoch,
                    best_f1=best_f1,
                    history=history,
                )

                print("Best checkpoint saved.")

        else:

            stage1_wait += 1

        if stage1_wait >= EARLY_STOPPING_PATIENCE:

            print("Stage 1 early stopping triggered.")
            break

    # ======================================
    # RESTORE BEST STAGE 1 MODEL
    # ======================================

    checkpoint = torch.load(
        BEST_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    best_f1 = checkpoint["best_f1"]

    # ======================================
    # STAGE 2: FINE-TUNE LAST BLOCK
    # ======================================

    print("\n========== STAGE 2 ==========")
    print("Fine-tuning DenseBlock4 and classifier")

    unfreeze_last_block(model)

    optimizer = torch.optim.AdamW(
        filter(
            lambda p: p.requires_grad,
            model.parameters(),
        ),
        lr=STAGE2_LR,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        min_lr=1e-7,
    )

    stage2_best = -1.0
    stage2_wait = 0

    for epoch in range(1, STAGE2_EPOCHS + 1):

        print(f"\nStage 2 | Epoch {epoch}/{STAGE2_EPOCHS}")

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            scaler,
            DEVICE,
        )

        validation_metrics = evaluate_specimens(
            model,
            validation_loader,
            DEVICE,
        )

        val_f1 = validation_metrics["f1"]

        scheduler.step(val_f1)

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Training loss: {train_loss:.4f}")
        print(f"Validation F1: {val_f1:.4f}")
        print(f"Validation accuracy: {validation_metrics['accuracy']:.4f}")
        print(f"Validation recall: {validation_metrics['recall']:.4f}")
        print(f"Validation AUC: {validation_metrics['roc_auc']}")
        print(f"Learning rate: {current_lr:.7f}")

        history.append({
            "stage": 2,
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_f1": val_f1,
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_precision": validation_metrics["precision"],
            "validation_recall": validation_metrics["recall"],
            "validation_auc": validation_metrics["roc_auc"],
            "learning_rate": current_lr,
        })

        if val_f1 > stage2_best:

            stage2_best = val_f1
            stage2_wait = 0

            if val_f1 > best_f1:

                best_f1 = val_f1

                save_checkpoint(
                    model,
                    optimizer,
                    stage=2,
                    epoch=epoch,
                    best_f1=best_f1,
                    history=history,
                )

                print("Best checkpoint saved.")

        else:

            stage2_wait += 1

        if stage2_wait >= EARLY_STOPPING_PATIENCE:

            print("Stage 2 early stopping triggered.")
            break

    # ======================================
    # SAVE TRAINING HISTORY
    # ======================================

    history_df = pd.DataFrame(history)

    history_path = METRICS_DIR / "training_history.csv"

    history_df.to_csv(
        history_path,
        index=False,
    )

    # ======================================
    # FINAL TEST EVALUATION
    # ======================================

    print("\n========== FINAL TEST ==========")

    checkpoint = torch.load(
        BEST_CHECKPOINT,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    test_metrics = evaluate_specimens(
        model,
        test_loader,
        DEVICE,
    )

    print("\nTest results:")
    print("Specimens:", test_metrics["specimens"])
    print("Accuracy:", test_metrics["accuracy"])
    print("Precision:", test_metrics["precision"])
    print("Recall:", test_metrics["recall"])
    print("F1-score:", test_metrics["f1"])
    print("ROC-AUC:", test_metrics["roc_auc"])
    print("Confusion matrix:")
    print(test_metrics["confusion_matrix"])

    test_results_path = METRICS_DIR / "test_results.csv"

    pd.DataFrame([{
        key: value
        for key, value in test_metrics.items()
        if key != "confusion_matrix"
    }]).to_csv(
        test_results_path,
        index=False,
    )

    print("\nTraining completed.")

    print("Best checkpoint:", BEST_CHECKPOINT)
    print("Training history:", history_path)
    print("Test results:", test_results_path)

    return model, test_metrics


if __name__ == "__main__":
    train_model()