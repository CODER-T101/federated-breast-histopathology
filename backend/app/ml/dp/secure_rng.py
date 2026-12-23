
import secrets
import math

import numpy as np
import torch


_BITS = 53
_SCALE = 1 << _BITS
_MASK = _SCALE - 1


def _secure_uniform(count):
    """Generate uniform values using OS-backed cryptographic randomness."""

    raw = secrets.token_bytes(count * 8)

    values = np.frombuffer(raw, dtype=np.uint64)
    values = values & np.uint64(_MASK)

    uniform = (values.astype(np.float64) + 0.5) / _SCALE

    # Explicitly prevent floating-point rounding to exactly 1.0.
    return np.minimum(uniform, np.nextafter(1.0, 0.0))


def _secure_standard_normal(count):
    """Generate Gaussian samples using Box-Muller and secure uniforms."""

    pairs = (count + 1) // 2

    u1 = _secure_uniform(pairs)
    u2 = _secure_uniform(pairs)

    radius = np.sqrt(-2.0 * np.log(u1))
    angle = 2.0 * math.pi * u2

    first = radius * np.cos(angle)
    second = radius * np.sin(angle)

    result = np.empty(pairs * 2, dtype=np.float64)
    result[0::2] = first
    result[1::2] = second

    return result[:count]


def secure_poisson_sample(num_specimens, sample_rate):
    """
    Independently select each specimen with probability sample_rate.
    """

    if num_specimens <= 0:
        raise ValueError("num_specimens must be positive.")

    if not 0 < sample_rate <= 1:
        raise ValueError("sample_rate must be in (0, 1].")

    selected = []

    for index in range(num_specimens):
        random_value = secrets.randbits(_BITS) / _SCALE

        if random_value < sample_rate:
            selected.append(index)

    return selected


def secure_gaussian_noise(
    reference,
    noise_multiplier,
    max_grad_norm,
    chunk_size=250_000,
):
    """
    Generate OS-CSPRNG-backed Gaussian noise.

    Uses four independent Gaussian samples summed and divided
    by two, plus one discarded sample, following the
    floating-point mitigation approach used by Opacus.

    Uniforms come from the OS CSPRNG (``secrets``) with 53 random bits;
    Box-Muller turns them into normal samples. Summing four samples and
    halving follows Opacus's secure mode, which reduces the floating-point
    leakage described by Mironov (2012). Tests check the mean and scale.
    """

    if noise_multiplier < 0:
        raise ValueError("noise_multiplier cannot be negative.")

    if max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    std = noise_multiplier * max_grad_norm

    if std == 0:
        return torch.zeros_like(reference)

    flat_size = reference.numel()

    output = torch.empty_like(reference).reshape(-1)

    # Discard one independent Gaussian sample.
    _secure_standard_normal(1)

    for start in range(0, flat_size, chunk_size):
        end = min(start + chunk_size, flat_size)
        count = end - start

        # Four independent Gaussian samples.
        noise = (
            _secure_standard_normal(count)
            + _secure_standard_normal(count)
            + _secure_standard_normal(count)
            + _secure_standard_normal(count)
        ) / 2.0

        noise *= std

        noise_tensor = torch.from_numpy(noise.copy()).to(
            device=reference.device,
            dtype=reference.dtype,
        )

        output[start:end] = noise_tensor

    return output.reshape(reference.shape)
