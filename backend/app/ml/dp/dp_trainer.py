"""Patient-level DP-SGD for the classifier head.

Privacy unit: one patient (all slides and images of that patient). Each
hospital keeps its own RDP accountant across rounds, so the reported epsilon
covers everything that hospital has released so far.

Each step: Poisson-sample patients with probability ``sample_rate`` (from
the OS CSPRNG), clip each sampled patient's gradient to ``max_grad_norm``,
sum, add Gaussian noise with std ``noise_multiplier * max_grad_norm`` and
divide by the *expected* batch size. The RDP accountant composes the steps.
"""
from __future__ import annotations

import math

import torch
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier

from app.ml.dp.aggregation import aggregate_unit_gradients
from app.ml.dp.secure_rng import secure_poisson_sample


def steps_per_epoch(sample_rate: float) -> int:
    return math.ceil(1.0 / sample_rate)


def calibrate_noise_multiplier(
    target_epsilon: float,
    delta: float,
    sample_rate: float,
    total_steps: int,
) -> float:
    """Smallest noise multiplier that keeps epsilon <= target after all steps."""
    return float(get_noise_multiplier(
        target_epsilon=target_epsilon,
        target_delta=delta,
        sample_rate=sample_rate,
        steps=total_steps,
        accountant="rdp",
    ))


def train_dp_head(
    head: torch.nn.Module,
    units: list[dict],
    device: torch.device,
    steps: int,
    sample_rate: float,
    noise_multiplier: float,
    max_grad_norm: float,
    learning_rate: float,
    delta: float,
    accountant: RDPAccountant,
) -> dict:
    if not units:
        raise ValueError("No privacy units available.")
    if not 0 < sample_rate <= 1:
        raise ValueError("sample_rate must be in (0, 1].")
    if noise_multiplier <= 0:
        raise ValueError("noise_multiplier must be positive.")
    if not 0 < delta < 1 / len(units):
        raise ValueError("delta must be below 1 / number of privacy units.")

    head.to(device).train()
    optimizer = torch.optim.AdamW(
        [p for p in head.parameters() if p.requires_grad], lr=learning_rate, weight_decay=1e-4
    )
    expected_batch_size = sample_rate * len(units)
    step_stats = []

    for _ in range(steps):
        selected = [units[i] for i in secure_poisson_sample(len(units), sample_rate)]
        step_stats.append(aggregate_unit_gradients(
            head, selected, device, noise_multiplier, max_grad_norm, expected_batch_size,
        ))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        accountant.step(noise_multiplier=noise_multiplier, sample_rate=sample_rate)

    return {
        "steps": steps,
        "epsilon": float(accountant.get_epsilon(delta=delta)),
        "delta": delta,
        "noise_multiplier": noise_multiplier,
        "sample_rate": sample_rate,
        "units": len(units),
        "mean_gradient_norm_before_clipping": (
            sum(s["mean_gradient_norm_before_clipping"] for s in step_stats) / len(step_stats)
        ),
        "clipped_fraction": sum(s["clipped_fraction"] for s in step_stats) / len(step_stats),
    }
