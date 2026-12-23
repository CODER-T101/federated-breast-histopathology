"""Flower server for patient-level differentially private federated training.

Run from backend/:
    python -m app.federated.dp_server --partition iid --validation-dir ../simulation/server
    python -m app.federated.dp_run_client --data-dir ../simulation/hospital_1   (one per hospital)
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from flwr.common import ndarrays_to_parameters
from flwr.server import ServerConfig, start_server
from flwr.server.strategy import FedAvg

from app.config import get_settings, normalize_partition
from app.federated.core import GlobalEvaluator, hospital_updates, initial_arrays
from app.federated.dp_core import dp_plan, dp_round_config
from app.ml.checkpoints import write_json
from app.simulation.network import SERVER_DATA, load_local_data
from app.training.progress import initialize_progress, record_round, update_progress


class DPFedAvg(FedAvg):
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
        record = self.evaluator.evaluate(server_round, parameters, {
            "participating_hospitals": int(self.last_fit_metrics.get("participating_hospitals", 0)),
            "max_epsilon": self.last_fit_metrics.get("max_epsilon"),
            "hospital_updates": self.last_updates,
        })
        record_round(record)
        update_progress("round_completed", current_round=server_round, latest_metrics=record)
        return record["validation_loss"], {
            key: float(value) for key, value in record.items()
            if isinstance(value, (int, float)) and value is not None
        }


def aggregate_fit_metrics(results):
    if not results:
        return {}
    # Hospitals send only data-independent values (epsilon, delta).
    return {
        "participating_hospitals": len(results),
        "max_epsilon": max(float(metrics["epsilon"]) for _, metrics in results),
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
    checkpoint = args.checkpoint or settings.checkpoints_dir / f"dp_federated_densenet121_{partition}.pth"
    plan = dp_plan()
    print(f"DP federated server | partition={partition} | rounds={settings.dp_rounds} | plan={plan}",
          flush=True)
    initialize_progress(settings.dp_rounds, settings.num_hospitals, partition=partition)
    update_progress("initializing", privacy=plan)

    evaluator = GlobalEvaluator(
        validation, checkpoint, mode="dp_federated",
        metadata={"partition": partition, "seed": settings.seed, "fold": settings.holdout_fold,
                  "aggregation": "FedAvg", "privacy": plan},
    )
    strategy = DPFedAvg(
        evaluator,
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=settings.num_hospitals,
        min_evaluate_clients=0,
        min_available_clients=settings.num_hospitals,
        initial_parameters=ndarrays_to_parameters(initial_arrays(settings.seed)),
        on_fit_config_fn=lambda server_round: dp_round_config(server_round, plan),
        fit_metrics_aggregation_fn=aggregate_fit_metrics,
        accept_failures=False,
    )
    start_server(
        server_address=settings.dp_server_bind_address,
        config=ServerConfig(num_rounds=settings.dp_rounds),
        strategy=strategy,
    )

    run_dir = os.environ.get("FBCA_TRAINING_RUN_DIR")
    write_json(
        Path(run_dir) / "summary.json" if run_dir else checkpoint.with_suffix(".summary.json"),
        {
            "partition": partition,
            "best_round": evaluator.tracker.best_step,
            "best_checkpoint": evaluator.checkpoint_path,
            "privacy": plan,
            "final_max_epsilon": evaluator.history[-1].get("max_epsilon") if evaluator.history else None,
            "history": evaluator.history,
        },
    )
    update_progress("completed", current_round=settings.dp_rounds)
    print(f"\nDP federated training completed. Best round: {evaluator.tracker.best_step}")


if __name__ == "__main__":
    main()
