"""Evaluate one or more checkpoints on the holdout test split.

Each checkpoint is evaluated at the decision threshold it selected on
validation. Results include patient-level bootstrap 95% intervals and, when
several checkpoints are given, paired bootstrap differences.

    python -m app.ml.evaluate \
        --checkpoint centralized=../artifacts/checkpoints/centralized_densenet121.pth \
        --checkpoint federated=../artifacts/checkpoints/federated_densenet121_iid.pth
"""
from __future__ import annotations

import argparse
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from app.config import get_settings
from app.ml.checkpoints import load_checkpoint, write_json
from app.ml.evaluation import paired_bootstrap_difference, predict_specimens, summarize
from app.ml.models import create_densenet121, get_device
from app.ml.torch_dataset import make_eval_loader


def evaluate_checkpoint(path: Path, data, device) -> tuple[pd.DataFrame, dict]:
    settings = get_settings()
    checkpoint = load_checkpoint(path)
    model = create_densenet121(pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    warnings = []
    threshold = checkpoint.get("threshold")
    if threshold is None:
        threshold = 0.5
        warnings.append("Checkpoint has no validation-selected threshold; using 0.5.")
    if checkpoint.get("split_version") != settings.split_version:
        warnings.append(
            "Checkpoint was trained on a different data split "
            f"({checkpoint.get('split_version', 'legacy specimen-level split')}); "
            "its test patients may overlap its training patients."
        )

    predictions, image_loss = predict_specimens(model, make_eval_loader(data), device)
    predictions["threshold"] = float(threshold)
    info = {
        "checkpoint": str(path),
        "mode": checkpoint.get("mode"),
        "partition": checkpoint.get("partition"),
        "round": checkpoint.get("round"),
        "image_loss": image_loss,
        "warnings": warnings,
    }
    return predictions, info


def parse_named(values: list[str]) -> dict[str, Path]:
    named = {}
    for value in values:
        name, _, path = value.rpartition("=")
        named[name or Path(path).stem] = Path(path)
    return named


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", action="append", required=True,
                        help="[name=]path; may be repeated")
    parser.add_argument("--split", default="test", help="split name or CSV path")
    parser.add_argument("--output", default="holdout_evaluation")
    args = parser.parse_args()

    split_path = Path(args.split) if args.split.endswith(".csv") else settings.split_csv(args.split)
    device = get_device()
    results, all_predictions = {}, {}

    for name, path in parse_named(args.checkpoint).items():
        print(f"\n===== {name}: {path}")
        predictions, info = evaluate_checkpoint(path, split_path, device)
        summary = summarize(predictions, settings.bootstrap_samples, settings.seed)
        results[name] = {**info, **summary}
        all_predictions[name] = predictions
        for warning in info["warnings"]:
            print("WARNING:", warning)
        print(json.dumps({k: summary[k] for k in ("specimens", "accuracy", "sensitivity",
                                                  "specificity", "roc_auc", "ci95")}, indent=2))

    comparisons = [
        {"first": a, "second": b, **paired_bootstrap_difference(
            all_predictions[a], all_predictions[b], "roc_auc",
            settings.bootstrap_samples, settings.seed)}
        for a, b in itertools.combinations(all_predictions, 2)
    ]

    split_info = (
        json.loads(settings.split_info_path.read_text(encoding="utf-8"))
        if settings.split_info_path.exists() else None
    )
    output = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split": str(split_path),
        "split_version": split_info.get("split_version") if split_info else None,
        "results": results,
        "paired_differences": comparisons,
    }
    write_json(settings.metrics_dir / f"{args.output}.json", output)
    pd.concat(
        [frame.assign(model=name) for name, frame in all_predictions.items()]
    ).to_csv(settings.metrics_dir / f"{args.output}_predictions.csv", index=False)
    print(f"\nSaved {settings.metrics_dir / (args.output + '.json')}")


if __name__ == "__main__":
    main()
