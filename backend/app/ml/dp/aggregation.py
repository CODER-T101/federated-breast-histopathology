import torch

from app.ml.dp.gradients import compute_clipped_unit_gradient
from app.ml.dp.secure_rng import secure_gaussian_noise


def aggregate_unit_gradients(
    head: torch.nn.Module,
    units: list[dict],
    device: torch.device,
    noise_multiplier: float,
    max_grad_norm: float,
    expected_batch_size: float,
) -> dict:
    """Sum clipped per-unit gradients, add Gaussian noise with standard deviation
    ``noise_multiplier * max_grad_norm``, divide by the expected batch size and
    store the result in ``.grad``.

    Dividing by the *expected* (not actual) batch size keeps the update a
    post-processing of the noisy sum, as required for Poisson-sampled DP-SGD.
    Empty batches still produce a noise-only step.
    """
    if expected_batch_size <= 0:
        raise ValueError("expected_batch_size must be positive.")
    if noise_multiplier < 0:
        raise ValueError("noise_multiplier cannot be negative.")

    parameters = [p for p in head.parameters() if p.requires_grad]
    sums = [torch.zeros_like(p) for p in parameters]
    norms = []

    for unit in units:
        gradients, norm = compute_clipped_unit_gradient(head, unit, device, max_grad_norm)
        norms.append(norm)
        for total, gradient in zip(sums, gradients):
            total.add_(gradient)

    for parameter, total in zip(parameters, sums):
        noise = secure_gaussian_noise(total, noise_multiplier, max_grad_norm)
        parameter.grad = (total + noise) / expected_batch_size

    return {
        "units": len(units),
        "mean_gradient_norm_before_clipping": sum(norms) / len(norms) if norms else 0.0,
        "clipped_fraction": (
            sum(norm > max_grad_norm for norm in norms) / len(norms) if norms else 0.0
        ),
    }
