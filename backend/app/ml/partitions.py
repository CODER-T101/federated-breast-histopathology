"""Simulated hospital partitions of the training split.

Every scheme assigns whole patients to hospitals, so a patient's slides are
never spread across hospitals.

* ``iid``          - each class is spread evenly across hospitals.
* ``label_skew``   - hospitals see very different benign/malignant mixes
                     (formerly called ``non_iid``).
* ``feature_skew`` - patients are spread evenly, but each hospital has its own
                     stain/scanner colour profile (applied at load time by
                     ``app.ml.transforms.hospital_stain_shift``).

Run: python -m app.ml.partitions
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.config import PARTITIONS, get_settings, normalize_partition
from app.ml.checkpoints import write_json

# Share of each class's patients given to each hospital under label skew
# with 3 hospitals. Mirrors the original 2/7/7 benign and 18/11/11 malignant
# specimen counts, so earlier 3-hospital results stay reproducible.
LABEL_SKEW_FRACTIONS = {
    "benign": (0.125, 0.4375, 0.4375),
    "malignant": (0.45, 0.275, 0.275),
}
# Concentration of the Dirichlet draw used for other hospital counts:
# smaller means more lopsided class mixes.
LABEL_SKEW_ALPHA = 0.5


def _split_counts(total: int, fractions) -> list[int]:
    raw = np.asarray(fractions, dtype=float) * total
    counts = np.floor(raw).astype(int)
    for index in np.argsort(raw - counts)[::-1][: total - counts.sum()]:
        counts[index] += 1
    return counts.tolist()


def _label_skew_fractions(patients: pd.DataFrame, num_hospitals: int, rng) -> dict:
    """Per-class hospital shares for label skew.

    3 hospitals use the fixed historical shares. Other counts draw shares
    from a Dirichlet distribution, redrawing until every hospital gets at
    least one patient.
    """
    if num_hospitals == 3:
        return LABEL_SKEW_FRACTIONS
    sizes = patients.groupby("label").size().to_dict()
    for _ in range(1000):
        fractions = {
            label: rng.dirichlet(np.full(num_hospitals, LABEL_SKEW_ALPHA)) for label in sizes
        }
        per_hospital = sum(
            np.asarray(_split_counts(size, fractions[label])) for label, size in sizes.items()
        )
        if per_hospital.min() >= 1:
            return fractions
    raise ValueError(f"Could not give each of {num_hospitals} hospitals a patient under label skew.")


def partition_patients(
    train: pd.DataFrame,
    partition: str,
    num_hospitals: int,
    seed: int,
) -> pd.DataFrame:
    """Return ``train`` with an added integer ``hospital_id`` column (1-based)."""
    partition = normalize_partition(partition)
    patients = train[["patient_id", "label"]].drop_duplicates().sort_values("patient_id")
    rng = np.random.default_rng(seed)
    assignment: dict[str, int] = {}

    if num_hospitals < 1:
        raise ValueError("num_hospitals must be at least 1.")
    if num_hospitals > len(patients):
        raise ValueError(
            f"{num_hospitals} hospitals but only {len(patients)} training patients; "
            "every hospital needs at least one patient."
        )

    fractions = _label_skew_fractions(patients, num_hospitals, rng) if partition == "label_skew" else None

    for label, group in patients.groupby("label"):
        ids = group["patient_id"].to_numpy()
        rng.shuffle(ids)

        if fractions is not None:
            counts = _split_counts(len(ids), fractions[label])
            hospital_of = np.repeat(np.arange(1, num_hospitals + 1), counts)
        else:
            hospital_of = (np.arange(len(ids)) % num_hospitals) + 1

        assignment.update(zip(ids, hospital_of.tolist()))

    result = train.copy()
    result["hospital_id"] = result["patient_id"].map(assignment).astype(int)

    if result.groupby("patient_id")["hospital_id"].nunique().max() != 1:
        raise AssertionError("A patient was assigned to more than one hospital.")
    for hospital_id in range(1, num_hospitals + 1):
        if not (result["hospital_id"] == hospital_id).any():
            raise ValueError(f"Hospital {hospital_id} received no patients.")
    return result


def write_partitions() -> None:
    settings = get_settings()
    train = pd.read_csv(settings.split_csv("train"), dtype={"patient_id": str})

    for partition in PARTITIONS:
        partitioned = partition_patients(
            train, partition, settings.num_hospitals, settings.seed
        )
        print(f"\n===== {partition} =====")
        for hospital_id in range(1, settings.num_hospitals + 1):
            hospital = partitioned[partitioned["hospital_id"] == hospital_id]
            path = settings.hospital_csv(hospital_id, partition)
            hospital.to_csv(path, index=False)
            by_label = (
                hospital.groupby("label")["specimen_id"].nunique().to_dict()
            )
            print(
                f"hospital_{hospital_id}: patients={hospital['patient_id'].nunique()} "
                f"specimens={by_label} images={len(hospital)} -> {path.name}"
            )

    # Lets the hospital clients refuse files written for a different count.
    write_json(settings.processed_dir / "partitions_info.json", {
        "num_hospitals": settings.num_hospitals,
        "partitions": list(PARTITIONS),
        "seed": settings.seed,
    })


if __name__ == "__main__":
    write_partitions()
