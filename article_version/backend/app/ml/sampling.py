
import torch
import pandas as pd

from torch.utils.data import WeightedRandomSampler


def create_specimen_balanced_sampler(dataframe, seed=42):
    """
    Equal expected sampling probability for:
    1. Each class
    2. Each specimen within its class
    3. Each image within its specimen
    """

    df = dataframe.reset_index(drop=True)

    specimen_counts = df.groupby("specimen_id").size()

    specimen_labels = (
        df[["specimen_id", "label_id"]]
        .drop_duplicates()
    )

    if specimen_labels["specimen_id"].duplicated().any():
        raise ValueError("A specimen has multiple labels.")

    class_specimen_counts = (
        specimen_labels.groupby("label_id")["specimen_id"]
        .nunique()
        .to_dict()
    )

    if len(class_specimen_counts) != 2:
        raise ValueError("Expected exactly two classes.")

    weights = []

    for _, row in df.iterrows():
        specimen_id = row["specimen_id"]
        label_id = int(row["label_id"])

        n_images = specimen_counts[specimen_id]
        n_specimens = class_specimen_counts[label_id]

        weight = 1.0 / (
            len(class_specimen_counts)
            * n_specimens
            * n_images
        )

        weights.append(weight)

    generator = torch.Generator()
    generator.manual_seed(seed)

    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(df),
        replacement=True,
        generator=generator,
    )
