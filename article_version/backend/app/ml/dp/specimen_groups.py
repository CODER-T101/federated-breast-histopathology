
from pathlib import Path

import pandas as pd

def normalize_image_path(image_path):
    """Convert Windows project paths to WSL paths when needed."""

    path = str(image_path)

    if path.startswith("E:\\"):
        path = path.replace("\\", "/")
        path = "/mnt/e/" + path[3:]

    return Path(path)
    
class SpecimenGroups:
    """
    Groups image records by specimen.

    One specimen is treated as one privacy unit.
    All images belonging to a specimen remain together.
    """

    def __init__(self, csv_path):
        self.csv_path = Path(csv_path)
        self.data = pd.read_csv(self.csv_path)

        required = {"image_path", "label_id", "specimen_id"}
        missing = required - set(self.data.columns)

        if missing:
            raise ValueError(f"Missing columns: {missing}")

        if self.data.empty:
            raise ValueError("Dataset is empty.")

        # Each specimen must have exactly one label.
        label_counts = (
            self.data.groupby("specimen_id")["label_id"].nunique()
        )

        if (label_counts > 1).any():
            raise ValueError("A specimen has multiple labels.")

        self.groups = []

        for specimen_id, group in self.data.groupby(
            "specimen_id",
            sort=True,
        ):
            self.groups.append({
                "specimen_id": specimen_id,
                "label": int(group["label_id"].iloc[0]),
                "image_paths": [
                    normalize_image_path(path)
                    for path in group["image_path"].tolist()
                ],
            })

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, index):
        return self.groups[index]

    def summary(self):
        image_counts = [
            len(group["image_paths"])
            for group in self.groups
        ]

        return {
            "specimens": len(self.groups),
            "images": sum(image_counts),
            "min_images_per_specimen": min(image_counts),
            "max_images_per_specimen": max(image_counts),
        }
