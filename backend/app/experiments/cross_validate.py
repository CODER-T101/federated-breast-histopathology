"""Patient-level k-fold cross-validation of every training mode.

For each fold (test = fold k, validation = fold k+1, train = the rest) and
each seed, every method is trained, its best-validation checkpoint and
threshold are kept, and it is evaluated on the fold's test patients. Over all
folds, every specimen is tested exactly once per seed.

Reported per method:
  * pooled out-of-fold metrics with patient-level bootstrap 95% intervals;
  * mean and standard deviation of per-fold metrics;
  * paired bootstrap differences in ROC-AUC against the centralized baseline.

    python -m app.experiments.cross_validate                       # everything
    python -m app.experiments.cross_validate --methods centralized federated_iid --folds 0 1
    python -m app.experiments.cross_validate --max-images-per-specimen 8   # quick run
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from app.config import get_settings
from app.federated.core import run_simulation
from app.federated.dp_core import run_dp_simulation
from app.ml.checkpoints import load_checkpoint, write_json
from app.ml.dataset import load_manifest
from app.ml.evaluation import compute_metrics, paired_bootstrap_difference, predict_specimens, summarize
from app.ml.models import create_densenet121, get_device
from app.ml.split_dataset import fold_split, load_folds
from app.ml.torch_dataset import make_eval_loader
from app.ml.trainer import train_centralized

METHODS = (
    "centralized",
    "federated_iid",
    "federated_label_skew",
    "federated_feature_skew",
    "fedprox_label_skew",
    "dp_federated_iid",
)
FOLD_METRICS = ("accuracy", "sensitivity", "specificity", "f1", "roc_auc", "log_loss")


def subsample(frame: pd.DataFrame, per_specimen: int | None, seed: int) -> pd.DataFrame:
    if not per_specimen:
        return frame
    shuffled = frame.sample(frac=1.0, random_state=seed)
    return shuffled.groupby("specimen_id").head(per_specimen).reset_index(drop=True)


def train_method(method: str, splits: dict, checkpoint, seed: int, device, metadata: dict) -> dict:
    settings = get_settings()
    if method == "centralized":
        return train_centralized(splits["train"], splits["validation"], checkpoint, seed,
                                 device=device, extra_metadata=metadata)
    if method.startswith("dp_federated_"):
        partition = method.removeprefix("dp_federated_")
        return run_dp_simulation(splits["train"], splits["validation"], partition, checkpoint,
                                 seed, device=device, metadata=metadata)
    if method.startswith("fedprox_"):
        partition = method.removeprefix("fedprox_")
        original = settings.fedprox_mu
        settings.fedprox_mu = original if original > 0 else 0.01
        try:
            return run_simulation(splits["train"], splits["validation"], partition, checkpoint,
                                  seed, device=device, metadata=metadata)
        finally:
            settings.fedprox_mu = original
    if method.startswith("federated_"):
        partition = method.removeprefix("federated_")
        original = settings.fedprox_mu
        settings.fedprox_mu = 0.0
        try:
            return run_simulation(splits["train"], splits["validation"], partition, checkpoint,
                                  seed, device=device, metadata=metadata)
        finally:
            settings.fedprox_mu = original
    raise ValueError(f"Unknown method {method!r}")


def predict_test_split(checkpoint_path, test, device) -> pd.DataFrame:
    checkpoint = load_checkpoint(checkpoint_path)
    model = create_densenet121(pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    predictions, _ = predict_specimens(model, make_eval_loader(test), device)
    predictions["threshold"] = float(checkpoint["threshold"])
    return predictions


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(settings.num_folds)))
    parser.add_argument("--seeds", nargs="+", type=int, default=[settings.seed])
    parser.add_argument("--max-images-per-specimen", type=int, default=None,
                        help="subsample training images for quick experiments")
    parser.add_argument("--output", default="cross_validation")
    args = parser.parse_args()

    device = get_device()
    manifest = load_manifest()
    folds = load_folds()
    run_dir = settings.artifacts_dir / "cross_validation" / datetime.now().strftime("%Y%m%d_%H%M%S")
    rows, fold_rows = [], []

    for seed in args.seeds:
        for fold in args.folds:
            splits = fold_split(manifest, folds, fold)
            splits["train"] = subsample(splits["train"], args.max_images_per_specimen, seed)
            for method in args.methods:
                print(f"\n########## seed={seed} fold={fold} method={method} ##########", flush=True)
                checkpoint = run_dir / f"seed{seed}_fold{fold}_{method}.pth"
                result = train_method(method, splits, checkpoint, seed, device,
                                      {"fold": fold, "cv_method": method})
                predictions = predict_test_split(checkpoint, splits["test"], device)
                predictions = predictions.assign(method=method, fold=fold, seed=seed)
                rows.append(predictions)

                metrics = compute_metrics(predictions["label_id"],
                                          predictions["malignant_probability"],
                                          predictions["threshold"].iloc[0])
                fold_rows.append({
                    "method": method, "fold": fold, "seed": seed,
                    "best_round": result.get("best_round", result.get("best_epoch")),
                    "threshold": result["threshold"],
                    "epsilon": result.get("epsilon"),
                    **{key: metrics[key] for key in FOLD_METRICS},
                })
                pd.concat(rows).to_csv(run_dir / "predictions.csv", index=False)
                pd.DataFrame(fold_rows).to_csv(run_dir / "per_fold.csv", index=False)

    predictions = pd.concat(rows, ignore_index=True)
    per_fold = pd.DataFrame(fold_rows)
    summary = {}

    for method, group in predictions.groupby("method"):
        pooled = [summarize(g, settings.bootstrap_samples, settings.seed)
                  for _, g in group.groupby("seed")]
        fold_stats = per_fold[per_fold["method"] == method]
        summary[method] = {
            "pooled_by_seed": pooled,
            "per_fold_mean": {m: float(fold_stats[m].mean()) for m in FOLD_METRICS},
            "per_fold_std": {m: float(fold_stats[m].std(ddof=1)) if len(fold_stats) > 1 else None
                             for m in FOLD_METRICS},
            "folds": int(fold_stats["fold"].nunique()),
            "seeds": int(fold_stats["seed"].nunique()),
            "max_epsilon": (float(fold_stats["epsilon"].max())
                            if fold_stats["epsilon"].notna().any() else None),
        }

    comparisons = []
    if "centralized" in summary:
        base = predictions[predictions["method"] == "centralized"]
        for method in summary:
            if method == "centralized":
                continue
            other = predictions[predictions["method"] == method]
            for seed in sorted(set(base["seed"]) & set(other["seed"])):
                # Folds have disjoint test patients, so specimen ids are unique.
                a = other[other["seed"] == seed]
                b = base[base["seed"] == seed]
                comparisons.append({
                    "method": method, "versus": "centralized", "seed": seed,
                    **paired_bootstrap_difference(a, b, "roc_auc", settings.bootstrap_samples, settings.seed),
                })

    output = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split_version": settings.split_version,
        "num_folds": settings.num_folds,
        "folds_run": args.folds,
        "seeds": args.seeds,
        "max_images_per_specimen": args.max_images_per_specimen,
        "settings": {
            "num_rounds": settings.num_rounds, "warmup_rounds": settings.warmup_rounds,
            "local_epochs": settings.local_epochs, "selection_metric": settings.selection_metric,
            "target_sensitivity": settings.target_sensitivity, "eval_crops": settings.eval_crops,
            "dp_target_epsilon": settings.dp_target_epsilon, "dp_rounds": settings.dp_rounds,
        },
        "methods": summary,
        "comparisons_vs_centralized": comparisons,
        "run_directory": run_dir,
    }
    write_json(run_dir / "summary.json", output)
    write_json(settings.metrics_dir / f"{args.output}.json", output)
    print(json.dumps({m: {k: v for k, v in s.items() if k != "pooled_by_seed"} for m, s in summary.items()},
                     indent=2, default=str))
    print(f"\nSaved {settings.metrics_dir / (args.output + '.json')}")


if __name__ == "__main__":
    main()
