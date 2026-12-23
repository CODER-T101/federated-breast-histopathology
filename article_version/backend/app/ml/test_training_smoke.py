
import torch
import torch.nn as nn

from app.ml.models import (
    create_densenet121,
    freeze_backbone,
    unfreeze_last_block,
    get_device,
)

from app.ml.torch_dataset import create_dataloaders

from app.ml.trainer import (
    TRAIN_CSV,
    VALIDATION_CSV,
    BATCH_SIZE,
    NUM_WORKERS,
    train_one_epoch,
    evaluate_specimens,
)


def main():

    device = get_device()

    print("Device:", device)

    # Load datasets
    train_loader, val_loader, _ = create_dataloaders(
        TRAIN_CSV,
        VALIDATION_CSV,
        TRAIN_CSV,  # Not used in this smoke test
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    # Load one batch only
    train_batch = next(iter(train_loader))
    val_batch = next(iter(val_loader))

    # Initialize model
    model = create_densenet121(
        num_classes=2,
        pretrained=True,
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda"),
    )

    # Stage 1
    print("\nTesting Stage 1...")

    freeze_backbone(model)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.001,
    )

    loss1 = train_one_epoch(
        model,
        [train_batch],
        optimizer,
        criterion,
        scaler,
        device,
    )

    print("Stage 1 loss:", loss1)

    # Stage 2
    print("\nTesting Stage 2...")

    unfreeze_last_block(model)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.0001,
    )

    loss2 = train_one_epoch(
        model,
        [train_batch],
        optimizer,
        criterion,
        scaler,
        device,
    )

    print("Stage 2 loss:", loss2)

    # Validation forward pass
    print("\nTesting specimen-level evaluation...")

    metrics = evaluate_specimens(
        model,
        val_loader,
        device,
    )

    print("Specimens evaluated:", metrics["specimens"])
    print("F1:", metrics["f1"])
    print("Accuracy:", metrics["accuracy"])

    if device.type == "cuda":
        print(
            "\nPeak GPU memory:",
            round(
                torch.cuda.max_memory_allocated() / (1024 ** 3),
                2,
            ),
            "GB",
        )

    print("\nGPU smoke test passed.")


if __name__ == "__main__":
    main()
