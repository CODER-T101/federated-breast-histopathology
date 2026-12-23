"""Recompute a checkpoint's decision threshold on the validation split.

Uses only validation data and the current ``threshold_strategy``; the model
weights are unchanged. The previous threshold is kept as
``previous_threshold``.

    python -m app.ml.recalibrate --checkpoint path/to/model.pth
"""
from __future__ import annotations

import argparse
from pathlib import Path

from app.config import get_settings
from app.ml.checkpoints import load_checkpoint, save_checkpoint
from app.ml.evaluation import compute_metrics, predict_specimens, select_threshold
from app.ml.models import create_densenet121, get_device
from app.ml.torch_dataset import make_eval_loader


def recalibrate(path: Path) -> dict:
    settings = get_settings()
    device = get_device()
    checkpoint = load_checkpoint(path)
    model = create_densenet121(pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    predictions, _ = predict_specimens(model, make_eval_loader(settings.split_csv("validation")), device)
    y, p = predictions["label_id"], predictions["malignant_probability"]
    threshold = select_threshold(y, p, settings.threshold_strategy, settings.target_sensitivity,
                                 settings.fixed_threshold)

    metadata = {k: v for k, v in checkpoint.items() if k != "model_state_dict"}
    metadata.update({
        "previous_threshold": checkpoint.get("threshold"),
        "threshold": threshold,
        "threshold_strategy": settings.threshold_strategy,
        "validation_metrics_at_threshold": compute_metrics(y, p, threshold),
    })
    save_checkpoint(path, model, **metadata)
    return {"previous": checkpoint.get("threshold"), "threshold": threshold,
            "validation": metadata["validation_metrics_at_threshold"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    args = parser.parse_args()
    for path in args.checkpoint:
        result = recalibrate(path)
        v = result["validation"]
        print(f"{path.name}: threshold {result['previous']} -> {result['threshold']:.4f} | "
              f"validation sens={v['sensitivity']:.3f} spec={v['specificity']} acc={v['accuracy']:.3f}")


if __name__ == "__main__":
    main()
