import torch
import torch.nn.functional as F


def compute_clipped_unit_gradient(
    head: torch.nn.Module,
    unit: dict,
    device: torch.device,
    max_grad_norm: float,
) -> tuple[list[torch.Tensor], float]:
    """Average gradient over all of one privacy unit's images, clipped to
    ``max_grad_norm``. Returns the clipped gradients and the pre-clip norm.

    All images of a unit (a patient) contribute to a single gradient, so the
    sensitivity of the summed gradient to adding or removing a patient is at
    most ``max_grad_norm``.
    """
    if max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive.")

    parameters = [p for p in head.parameters() if p.requires_grad]
    features = unit["features"].to(device)
    labels = torch.full((features.shape[0],), unit["label"], dtype=torch.long, device=device)

    loss = F.cross_entropy(head(features), labels)
    gradients = torch.autograd.grad(loss, parameters)

    norm = torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(g) for g in gradients])
    ).item()
    scale = min(1.0, max_grad_norm / (norm + 1e-12))
    return [g * scale for g in gradients], norm
