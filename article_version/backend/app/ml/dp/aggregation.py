
import torch

from app.ml.dp.gradients import compute_clipped_specimen_gradient
from app.ml.dp.secure_rng import secure_gaussian_noise


def aggregate_specimen_gradients(
    model,
    selected_specimens,
    device,
    noise_multiplier,
    max_grad_norm=1.0,
    expected_batch_size=None,
    batch_size=8,
    transform=None,
):
    """
    Aggregate independently clipped specimen gradients,
    add Gaussian noise, and normalize by expected batch size.

    Experimental implementation; not yet a complete
    differential privacy guarantee.
    """

    if expected_batch_size is None or expected_batch_size <= 0:
        raise ValueError("expected_batch_size must be positive.")

    if noise_multiplier < 0:
        raise ValueError("noise_multiplier cannot be negative.")

    parameters = [
        p for p in model.parameters() if p.requires_grad
    ]

    if not parameters:
        raise RuntimeError("Model has no trainable parameters.")

    gradient_sums = [
        torch.zeros_like(parameter, device=device)
        for parameter in parameters
    ]

    clipping_norms = []

    for specimen in selected_specimens:
        model.zero_grad(set_to_none=True)

        result = compute_clipped_specimen_gradient(
            model=model,
            specimen=specimen,
            device=device,
            max_grad_norm=max_grad_norm,
            batch_size=batch_size,
            transform=transform,
        )

        clipping_norms.append(
            result["gradient_norm_after_clipping"]
        )

        for index, parameter in enumerate(parameters):
            if parameter.grad is None:
                raise RuntimeError(
                    "A trainable parameter has no gradient."
                )

            gradient_sums[index].add_(parameter.grad.detach())

    model.zero_grad(set_to_none=True)

    for parameter, gradient_sum in zip(parameters, gradient_sums):
        noisy_gradient = secure_gaussian_noise(
            reference=gradient_sum,
            noise_multiplier=noise_multiplier,
            max_grad_norm=max_grad_norm,
        )

        parameter.grad = noisy_gradient / expected_batch_size

    return {
        "selected_specimens": len(selected_specimens),
        "mean_clipped_gradient_norm": (
            sum(clipping_norms) / len(clipping_norms)
            if clipping_norms else 0.0
        ),
    }
