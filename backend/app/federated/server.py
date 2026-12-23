"""Flower server for federated DenseNet121 training.

Run (each command in its own terminal, from backend/):
    python -m app.simulation.network --hospitals 3 --partition iid
    python -m app.federated.server --partition iid --validation-dir ../simulation/server
    python -m app.federated.run_client --data-dir ../simulation/hospital_1   (one per hospital)

The dashboard's training manager launches the same processes, or one Docker
container per hospital (app.simulation.docker).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from flwr.common import ndarrays_to_parameters
from flwr.server import ServerConfig, start_server
from flwr.server.strategy import FedAvg

from app.config import get_settings, normalize_partition
from app.federated.core import GlobalEvaluator, hospital_updates, initial_arrays, round_config
from app.ml.checkpoints import write_json
from app.simulation.network import SERVER_DATA, load_local_data
from app.training.progress import initialize_progress, record_round, update_progress


class TrackedFedAvg(FedAvg):
    """FedAvg that validates every round and keeps the best global model."""

    def __init__(self, evaluator: GlobalEvaluator, **kwargs):
        self.evaluator = evaluator
        self.last_fit_metrics: dict = {}
        self.last_updates: list[dict] = []
        super().__init__(evaluate_fn=self._evaluate_global, **kwargs)

    def aggregate_fit(self, server_round, results, failures):
        parameters, metrics = super().aggregate_fit(server_round, results, failures)
        self.last_fit_metrics = dict(metrics or {})
        self.last_updates = hospital_updates(results)
        return parameters, metrics

    def _evaluate_global(self, server_round, parameters, config):
        update_progress("validating", current_round=server_round)
        record = self.evaluator.evaluate(
            server_round,
            parameters,
            {
                "participating_hospitals": int(
                    self.last_fit_metrics.get("participating_hospitals", 0)
                ),
                "weighted_train_loss": self.last_fit_metrics.get("weighted_train_loss"),
                "hospital_updates": self.last_updates,
            },
        )
        record_round(record)
        update_progress("round_completed", current_round=server_round, latest_metrics=record)
        metrics = {
            key: float(value)
            for key, value in record.items()
            if isinstance(value, (int, float)) and value is not None
        }
        return record["validation_loss"], metrics


def aggregate_fit_metrics(results):
    total = sum(num_examples for num_examples, _ in results)
    if total == 0:
        return {"participating_hospitals": len(results)}
    return {
        "weighted_train_loss": float(
            sum(n * metrics["train_loss"] for n, metrics in results) / total
        ),
        "participating_hospitals": len(results),
    }


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser()
    parser.add_argument("--partition", default=os.environ.get("FBCA_PARTITION", "iid"))
    parser.add_argument("--checkpoint", type=Path, default=os.environ.get("FBCA_CHECKPOINT_PATH"))
    parser.add_argument("--validation-dir", type=Path, default=os.environ.get("FBCA_VALIDATION_DIR"),
                        help="The coordinator's own folder in the simulated network.")
    args = parser.parse_args()
    validation = (
        load_local_data(args.validation_dir, SERVER_DATA)
        if args.validation_dir else settings.split_csv("validation")
    )

    partition = normalize_partition(args.partition)
    checkpoint = args.checkpoint or (
        settings.checkpoints_dir / f"federated_densenet121_{partition}.pth"
    )

    print(
        f"Federated server | partition={partition} | hospitals={settings.num_hospitals} | "
        f"rounds={settings.num_rounds} (head-only warmup: {settings.warmup_rounds}) | "
        f"local epochs={settings.local_epochs} | fedprox_mu={settings.fedprox_mu} | "
        f"listening on {settings.server_bind_address}",
        flush=True,
    )
    initialize_progress(settings.num_rounds, settings.num_hospitals, partition=partition)

    evaluator = GlobalEvaluator(
        validation,
        checkpoint,
        mode="federated",
        metadata={
            "partition": partition,
            "seed": settings.seed,
            "fold": settings.holdout_fold,
            "aggregation": "FedProx" if settings.fedprox_mu > 0 else "FedAvg",
        },
    )
    strategy = TrackedFedAvg(
        evaluator,
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=settings.num_hospitals,
        min_evaluate_clients=0,
        min_available_clients=settings.num_hospitals,
        initial_parameters=ndarrays_to_parameters(initial_arrays(settings.seed)),
        on_fit_config_fn=round_config,
        fit_metrics_aggregation_fn=aggregate_fit_metrics,
        accept_failures=False,
    )

    start_server(
        server_address=settings.server_bind_address,
        config=ServerConfig(num_rounds=settings.num_rounds),
        strategy=strategy,
    )

    summary = {
        "partition": partition,
        "best_round": evaluator.tracker.best_step,
        "best_checkpoint": evaluator.checkpoint_path,
        "last_checkpoint": evaluator.last_checkpoint_path,
        "threshold": evaluator.tracker.best_metrics.get("selected_threshold"),
        "history": evaluator.history,
    }
    run_dir = os.environ.get("FBCA_TRAINING_RUN_DIR")
    write_json(
        Path(run_dir) / "summary.json" if run_dir else checkpoint.with_suffix(".summary.json"),
        summary,
    )
    update_progress("completed", current_round=settings.num_rounds)
    print(f"\nFederated training completed. Best round: {summary['best_round']} -> {checkpoint}")


if __name__ == "__main__":
    main()
