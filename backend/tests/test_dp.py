import numpy as np
import pytest
import torch
from opacus.accountants import RDPAccountant

from app.ml.dp.aggregation import aggregate_unit_gradients
from app.ml.dp.dp_trainer import calibrate_noise_multiplier, train_dp_head
from app.ml.dp.gradients import compute_clipped_unit_gradient
from app.ml.dp.secure_rng import secure_gaussian_noise, secure_poisson_sample

DEVICE = torch.device("cpu")


def _head():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Dropout(0.0), torch.nn.Linear(16, 2))


def _units(n=20):
    generator = torch.Generator().manual_seed(1)
    return [
        {"unit_id": i, "label": i % 2,
         "features": torch.randn(3 + i % 4, 16, generator=generator) + (2 * (i % 2) - 1) * 2.0}
        for i in range(n)
    ]


@pytest.mark.parametrize("max_norm", [0.1, 1.0])
def test_unit_gradient_is_clipped(max_norm):
    head = _head()
    for unit in _units():
        gradients, _ = compute_clipped_unit_gradient(head, unit, DEVICE, max_norm)
        norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in gradients]))
        assert norm <= max_norm + 1e-5


def test_noise_has_expected_scale():
    noise = secure_gaussian_noise(torch.zeros(200_000), noise_multiplier=2.0, max_grad_norm=0.5)
    assert noise.std().item() == pytest.approx(1.0, rel=0.02)
    assert abs(noise.mean().item()) < 0.01


def test_poisson_sampling_rate():
    counts = [len(secure_poisson_sample(1000, 0.2)) for _ in range(20)]
    assert np.mean(counts) == pytest.approx(200, rel=0.05)


def test_noise_only_step_for_empty_batch():
    head = _head()
    aggregate_unit_gradients(head, [], DEVICE, noise_multiplier=1.0, max_grad_norm=1.0,
                             expected_batch_size=2.0)
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters())


def test_calibrated_noise_meets_target_epsilon():
    steps, rate, delta = 20, 0.25, 1e-5
    sigma = calibrate_noise_multiplier(8.0, delta, rate, steps)
    accountant = RDPAccountant()
    for _ in range(steps):
        accountant.step(noise_multiplier=sigma, sample_rate=rate)
    assert accountant.get_epsilon(delta) <= 8.0 + 0.05


def test_train_dp_head_reports_epsilon_and_learns():
    head = _head()
    units = _units(40)
    accountant = RDPAccountant()
    result = train_dp_head(head, units, DEVICE, steps=40, sample_rate=0.5, noise_multiplier=0.5,
                           max_grad_norm=1.0, learning_rate=0.05, delta=1e-5, accountant=accountant)
    assert result["epsilon"] > 0
    head.eval()
    with torch.no_grad():
        predictions = [head(u["features"]).mean(0).argmax().item() for u in units]
    accuracy = np.mean([p == u["label"] for p, u in zip(predictions, units)])
    assert accuracy > 0.6


def test_delta_must_be_below_one_over_n():
    with pytest.raises(ValueError, match="delta"):
        train_dp_head(_head(), _units(5), DEVICE, steps=1, sample_rate=0.5, noise_multiplier=1.0,
                      max_grad_norm=1.0, learning_rate=0.1, delta=0.5, accountant=RDPAccountant())


# ------------------------------------------------- hospital-side budget

from app.federated.dp_core import (  # noqa: E402
    DPLocalTrainer,
    PrivacyBudgetExceeded,
    dp_plan,
    dp_round_config,
    projected_epsilon,
)


def _bare_hospital():
    """A DP hospital without data or a model, for budget checks only."""
    hospital = DPLocalTrainer.__new__(DPLocalTrainer)
    hospital.hospital_id = 1
    hospital.accountant = RDPAccountant()
    return hospital


def _spend(hospital, config):
    hospital.accountant.history.append(
        (config["noise_multiplier"], config["sample_rate"], config["steps"]))


def test_projected_epsilon_matches_real_steps():
    accountant = RDPAccountant()
    projected = projected_epsilon(accountant, 1.2, 0.25, 12, 1e-5)
    for _ in range(12):
        accountant.step(noise_multiplier=1.2, sample_rate=0.25)
    assert projected == pytest.approx(accountant.get_epsilon(1e-5), rel=1e-9)
    assert accountant.history == [(1.2, 0.25, 12)]  # the projection did not spend anything


def test_hospital_accepts_the_planned_run_and_refuses_one_round_more(settings):
    hospital = _bare_hospital()
    plan = dp_plan()
    for server_round in range(1, settings.dp_rounds + 1):
        config = dp_round_config(server_round, plan)
        assert hospital.check_budget(config) <= settings.dp_target_epsilon + 1e-6
        _spend(hospital, config)
    with pytest.raises(PrivacyBudgetExceeded, match="refuses round"):
        hospital.check_budget(dp_round_config(settings.dp_rounds + 1, plan))


def test_hospital_refuses_too_little_noise(settings):
    config = dp_round_config(1, dp_plan())
    for weaker in (config["noise_multiplier"] / 10, 0.0):
        with pytest.raises(PrivacyBudgetExceeded):
            _bare_hospital().check_budget({**config, "noise_multiplier": weaker})


def test_hospital_uses_its_own_delta_not_the_servers(settings):
    config = dp_round_config(1, dp_plan())
    # A server asking for a huge delta must not make a round look cheaper.
    relaxed = {**config, "delta": 0.5}
    assert _bare_hospital().check_budget(relaxed) == pytest.approx(_bare_hospital().check_budget(config))
