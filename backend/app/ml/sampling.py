import torch
from torch.utils.data import WeightedRandomSampler


def create_specimen_balanced_sampler(dataframe, seed: int = 42) -> WeightedRandomSampler:
    """Equal expected sampling probability for each class present, each specimen
    within its class, and each image within its specimen.

    A hospital may hold only one class (e.g. under label skew); its samples are
    then balanced across specimens only.
    """
    df = dataframe.reset_index(drop=True)

    specimen_labels = df[["specimen_id", "label_id"]].drop_duplicates()
    if specimen_labels["specimen_id"].duplicated().any():
        raise ValueError("A specimen has multiple labels.")

    class_specimen_counts = specimen_labels.groupby("label_id")["specimen_id"].nunique()
    if len(class_specimen_counts) == 0:
        raise ValueError("No labelled specimens.")

    images_per_specimen = df.groupby("specimen_id")["specimen_id"].transform("size")
    specimens_in_class = df["label_id"].map(class_specimen_counts)
    weights = 1.0 / (len(class_specimen_counts) * specimens_in_class * images_per_specimen)

    generator = torch.Generator()
    generator.manual_seed(seed)

    return WeightedRandomSampler(
        weights=torch.as_tensor(weights.to_numpy(copy=True), dtype=torch.double),
        num_samples=len(df),
        replacement=True,
        generator=generator,
    )
