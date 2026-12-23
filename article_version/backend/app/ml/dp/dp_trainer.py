
import math
import torch

from opacus.accountants import RDPAccountant

from app.ml.dp.secure_rng import secure_poisson_sample
from app.ml.dp.aggregation import aggregate_specimen_gradients


def train_dp(
    model,
    specimen_groups,
    device,
    epochs=1,
    sample_rate=0.1,
    noise_multiplier=1.0,
    max_grad_norm=1.0,
    learning_rate=0.0001,
    batch_size=8,
    delta=1e-5,
    seed=42,
    accountant=None,
):
    """
    Experimental specimen-level DP-SGD training loop.

    Privacy unit: one specimen.

    NOTE:
    This implementation uses a custom OS-CSPRNG-backed
    sampling and Gaussian-noise implementation.
    The reported epsilon is experimental and must not be
    treated as a formal privacy guarantee until the
    finite-precision mechanism and accountant assumptions
    have been independently validated.
    """

    if epochs < 1:
        raise ValueError("epochs must be at least 1.")

    if not 0 < sample_rate <= 1:
        raise ValueError("sample_rate must be in (0, 1].")

    if noise_multiplier <= 0:
        raise ValueError("noise_multiplier must be positive.")

    if max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive.")

    num_specimens = len(specimen_groups)

    if num_specimens == 0:
        raise ValueError("No specimens available.")

    if not 0 < delta < 1:
        raise ValueError("delta must be between 0 and 1.")

    expected_batch_size = sample_rate * num_specimens

    # Approximately one expected pass over the dataset per epoch.
    steps_per_epoch = math.ceil(1.0 / sample_rate)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        weight_decay=0.0001,
    )

    if accountant is None:
        accountant = RDPAccountant()


    history = []

    model.to(device)

    for epoch in range(epochs):
        epoch_norms = []

        for step in range(steps_per_epoch):

            selected_indices = secure_poisson_sample(
                num_specimens=num_specimens,
                sample_rate=sample_rate,
            )

            selected_specimens = [
                specimen_groups[index]
                for index in selected_indices
            ]

            result = aggregate_specimen_gradients(
                model=model,
                selected_specimens=selected_specimens,
                device=device,
                noise_multiplier=noise_multiplier,
                max_grad_norm=max_grad_norm,
                expected_batch_size=expected_batch_size,
                batch_size=batch_size,
            )

            # Includes noise-only updates for empty batches.
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            # Account for this Poisson-sampled Gaussian step.
            accountant.step(
                noise_multiplier=noise_multiplier,
                sample_rate=sample_rate,
            )

            epoch_norms.append(
                result["mean_clipped_gradient_norm"]
            )

        epsilon = accountant.get_epsilon(delta=delta)

        epoch_result = {
            "epoch": epoch + 1,
            "steps": steps_per_epoch,
            "epsilon": epsilon,
            "delta": delta,
            "mean_clipped_gradient_norm": (
                sum(epoch_norms) / len(epoch_norms)
            ),
        }

        history.append(epoch_result)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Epsilon: {epsilon:.4f} | "
            f"Delta: {delta}"
        )

    return {
        "model": model,
        "optimizer": optimizer,
        "accountant": accountant,
        "history": history,
        "epsilon": accountant.get_epsilon(delta=delta),
        "delta": delta,
        "sample_rate": sample_rate,
        "noise_multiplier": noise_multiplier,
        "max_grad_norm": max_grad_norm,
        "num_specimens": num_specimens,
        "total_steps": epochs * steps_per_epoch,
    }
