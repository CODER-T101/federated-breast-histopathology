import torch
import torch.nn as nn

from opacus.validators import ModuleValidator

from app.ml.models import create_densenet121, freeze_backbone, get_device
from app.ml.dp.specimen_groups import SpecimenGroups
from app.ml.dp.dp_trainer import train_dp


def main():
    torch.manual_seed(42)

    device = get_device()

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # Load Hospital 1 specimen groups.
    groups = SpecimenGroups("../data/processed/hospital_1.csv")

    print("\nHospital dataset:", groups.summary())

    # Create DenseNet121 and convert BatchNorm to GroupNorm.
    model = create_densenet121(
        num_classes=2,
        pretrained=False,
    )

    model = ModuleValidator.fix(model)

    errors = ModuleValidator.validate(model, strict=False)

    if errors:
        raise RuntimeError(f"Model validation failed: {errors}")

    # Smoke test only: train classifier parameters.
    freeze_backbone(model)

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Trainable parameters:", trainable)

    print("\nStarting one-epoch DP smoke test...")

    result = train_dp(
        model=model,
        specimen_groups=groups,
        device=device,
        epochs=1,
        sample_rate=0.1,
        noise_multiplier=1.0,
        max_grad_norm=1.0,
        learning_rate=0.0001,
        batch_size=8,
        delta=1e-5,
    )

    print("\nSmoke test completed.")

    print("Total steps:", result["total_steps"])
    print("Experimental epsilon:", result["epsilon"])
    print("Delta:", result["delta"])
    print("History:", result["history"])


if __name__ == "__main__":
    main()
