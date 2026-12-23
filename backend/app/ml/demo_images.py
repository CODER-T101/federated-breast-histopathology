"""Pick dashboard demo images from held-out test patients only.

Run after app.ml.split_dataset: python -m app.ml.demo_images
"""
from __future__ import annotations

import pandas as pd

from app.config import get_settings


def build_demo_images(per_class: int = 5, magnification: int = 40) -> pd.DataFrame:
    settings = get_settings()
    test = pd.read_csv(settings.split_csv("test"), dtype={"patient_id": str})
    first_images = (
        test[test["magnification"] == magnification]
        .sort_values(["specimen_id", "image_number"])
        .drop_duplicates("specimen_id")
    )
    demo = (
        first_images.groupby("label", group_keys=False)
        .head(per_class)[["label", "specimen_id", "magnification", "image_path"]]
    )
    output = settings.processed_dir / "demo_test_images.csv"
    demo.to_csv(output, index=False)
    print(f"Wrote {len(demo)} held-out demo images to {output}")
    return demo


if __name__ == "__main__":
    build_demo_images()
