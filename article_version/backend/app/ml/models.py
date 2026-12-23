
import torch
import torch.nn as nn
from opacus.validators import ModuleValidator
from torchvision import models


def create_densenet121(
    num_classes=2,
    pretrained=True,
    dropout=0.3,
):
    """
    Create DenseNet121 for benign/malignant
    breast histopathology classification.
    """

    weights = (
        models.DenseNet121_Weights.DEFAULT
        if pretrained
        else None
    )

    model = models.densenet121(weights=weights)

    input_features = model.classifier.in_features

    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(input_features, num_classes),
    )

    return model

def create_dp_densenet121(
    num_classes=2,
    pretrained=True,
    dropout=0.3,
):
    """Create a GroupNorm DenseNet121 for experimental DP training."""

    model = create_densenet121(
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=dropout,
    )

    model = ModuleValidator.fix(model)

    errors = ModuleValidator.validate(model, strict=False)

    if errors:
        raise RuntimeError(f"DP model validation failed: {errors}")

    return model


def freeze_backbone(model):
    """
    Stage 1:
    Freeze DenseNet121 feature extractor.
    Train only the classifier.
    """

    for param in model.features.parameters():
        param.requires_grad = False

    for param in model.classifier.parameters():
        param.requires_grad = True


def unfreeze_last_block(model):
    """
    Stage 2:
    Fine-tune the final DenseNet block and classifier.
    """

    for param in model.features.parameters():
        param.requires_grad = False

    for param in model.features.denseblock4.parameters():
        param.requires_grad = True

    for param in model.features.norm5.parameters():
        param.requires_grad = True

    for param in model.classifier.parameters():
        param.requires_grad = True


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


if __name__ == "__main__":

    device = get_device()

    model = create_densenet121(pretrained=True)
    model = model.to(device)

    freeze_backbone(model)

    print("Model: DenseNet121")
    print("Device:", device)

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
        if device.type == "cuda"
        else "CPU"
    )

    print(
        "Total parameters:",
        sum(p.numel() for p in model.parameters())
    )

    print(
        "Trainable parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    )
