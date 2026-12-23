
import torch
import torch.nn.functional as F

from app.ml.dp.specimen_loader import load_specimen_batches


def compute_clipped_specimen_gradient(
    model,
    specimen,
    device,
    max_grad_norm=1.0,
    batch_size=8,
    transform=None,
):
    """
    Computes one average gradient per specimen and clips it.

    All images belonging to the specimen contribute to
    one gradient, making the specimen the privacy unit.

    This function does not add noise or perform privacy accounting.
    """

    if max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive.")

    model.train()
    model.zero_grad(set_to_none=True)

    total_images = len(specimen["image_paths"])

    if total_images == 0:
        raise ValueError("Specimen contains no images.")

    label = torch.tensor(
        [specimen["label"]],
        dtype=torch.long,
        device=device,
    )

    for images in load_specimen_batches(
        specimen,
        batch_size=batch_size,
        transform=transform,
    ):
        images = images.to(device)

        labels = label.expand(images.shape[0])

        logits = model(images)

        # Weight each batch by its share of the specimen's images.
        loss = (
            F.cross_entropy(logits, labels, reduction="sum")
            / total_images
        )

        loss.backward()

    parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.grad is not None
    ]

    if not parameters:
        raise RuntimeError("No gradients were calculated.")

    gradient_norm = torch.linalg.vector_norm(
        torch.stack([
            torch.linalg.vector_norm(parameter.grad.detach(), 2)
            for parameter in parameters
        ]),
        2,
    )

    clipping_factor = min(
        1.0,
        max_grad_norm / (gradient_norm.item() + 1e-12),
    )

    for parameter in parameters:
        parameter.grad.mul_(clipping_factor)

    return {
        "specimen_id": specimen["specimen_id"],
        "images": total_images,
        "gradient_norm_before_clipping": gradient_norm.item(),
        "gradient_norm_after_clipping": (
            gradient_norm.item() * clipping_factor
        ),
        "clipping_factor": clipping_factor,
    }
