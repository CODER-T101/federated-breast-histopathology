
import torch


def poisson_sample_specimens(
    num_specimens,
    sample_rate,
    generator=None,
):
    """
    Independently sample each specimen with probability q.

    Returns selected specimen indices.
    Each specimen is selected at most once per step.
    """

    if num_specimens <= 0:
        raise ValueError("num_specimens must be positive.")

    if not 0 < sample_rate <= 1:
        raise ValueError("sample_rate must be in (0, 1].")

    selected = torch.rand(
        num_specimens,
        generator=generator,
    ) < sample_rate

    return torch.where(selected)[0].tolist()
