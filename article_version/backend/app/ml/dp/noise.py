
import torch


def add_gaussian_noise(
    tensor,
    noise_multiplier,
    max_grad_norm,
):
    """
    Add Gaussian noise to an already aggregated,
    specimen-level clipped gradient.

    This utility alone does not provide a complete
    differential privacy guarantee.
    """

    if noise_multiplier < 0:
        raise ValueError("noise_multiplier cannot be negative.")

    if max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive.")

    noise_std = noise_multiplier * max_grad_norm

    noise = torch.randn_like(tensor) * noise_std

    return tensor + noise
