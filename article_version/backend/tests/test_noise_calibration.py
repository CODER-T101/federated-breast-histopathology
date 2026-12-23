import torch

from app.ml.dp.secure_rng import secure_gaussian_noise


def main():
    reference = torch.zeros(500_000, device="cuda")

    samples = secure_gaussian_noise(
        reference=reference,
        noise_multiplier=1.0,
        max_grad_norm=1.0,
    )

    print("Device:", samples.device)
    print("Mean:", samples.mean().item())
    print("Standard deviation:", samples.std().item())
    print("All finite:", torch.isfinite(samples).all().item())

    assert torch.isfinite(samples).all()
    assert abs(samples.mean().item()) < 0.02
    assert abs(samples.std().item() - 1.0) < 0.02

    print("\nNoise calibration smoke test PASSED.")


if __name__ == "__main__":
    main()
