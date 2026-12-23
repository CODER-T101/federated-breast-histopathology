
from pathlib import Path
import pandas as pd
import torch

from app.ml.sampling import create_specimen_balanced_sampler


PROJECT_ROOT = Path(__file__).resolve().parents[3]
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"

df = pd.read_csv(TRAIN_PATH)

sampler = create_specimen_balanced_sampler(df)

weights = sampler.weights.numpy()

df["sampling_weight"] = weights

print("EXPECTED CLASS PROBABILITIES")

class_probabilities = df.groupby("label")[
    "sampling_weight"
].sum()

print(class_probabilities)

print("\nEXPECTED SPECIMEN PROBABILITY WITHIN EACH CLASS")

specimen_probabilities = (
    df.groupby(["label", "specimen_id"])["sampling_weight"]
    .sum()
    .groupby("label")
    .agg(["min", "max", "mean"])
)

print(specimen_probabilities)

print("\nSIMULATED SAMPLING")

sampled_indices = list(iter(sampler))
sampled_df = df.iloc[sampled_indices]

print(sampled_df["label"].value_counts())
print(
    "\nUnique sampled specimens:",
    sampled_df["specimen_id"].nunique()
)

print("\nSampling verification completed.")
