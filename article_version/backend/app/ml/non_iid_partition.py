
from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TRAIN_PATH = PROCESSED_DIR / "train.csv"

RANDOM_STATE = 42

# Number of specimens assigned to each hospital by class.
DISTRIBUTION = {
    "hospital_1": {"benign": 2, "malignant": 18},
    "hospital_2": {"benign": 7, "malignant": 11},
    "hospital_3": {"benign": 7, "malignant": 11},
}


def create_non_iid_partitions():
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Training CSV not found: {TRAIN_PATH}")

    df = pd.read_csv(TRAIN_PATH)

    specimens = (
        df[["specimen_id", "label"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    assignments = []

    for label in ["benign", "malignant"]:
        class_specimens = specimens[
            specimens["label"] == label
        ].sample(frac=1, random_state=RANDOM_STATE)

        cursor = 0

        for hospital_id, distribution in DISTRIBUTION.items():
            count = distribution[label]

            selected = class_specimens.iloc[
                cursor:cursor + count
            ]

            if len(selected) != count:
                raise ValueError(
                    f"Not enough {label} specimens for {hospital_id}"
                )

            for specimen_id in selected["specimen_id"]:
                assignments.append({
                    "specimen_id": specimen_id,
                    "hospital_id": hospital_id,
                })

            cursor += count

        if cursor != len(class_specimens):
            raise ValueError(
                f"Not all {label} specimens were assigned."
            )

    assignment_df = pd.DataFrame(assignments)

    partitioned = df.merge(
        assignment_df,
        on="specimen_id",
        how="left",
        validate="many_to_one",
    )

    for hospital_id in DISTRIBUTION:
        hospital_df = partitioned[
            partitioned["hospital_id"] == hospital_id
        ].copy()

        output_path = (
            PROCESSED_DIR / f"{hospital_id}_non_iid.csv"
        )

        hospital_df.to_csv(output_path, index=False)

        print(f"\n{hospital_id.upper()} - NON-IID")
        print(f"Specimens: {hospital_df['specimen_id'].nunique()}")
        print(f"Images: {len(hospital_df)}")
        print(
            hospital_df.groupby("label")["specimen_id"]
            .nunique()
            .to_string()
        )
        print(f"Saved: {output_path}")

    # Verify specimen isolation and complete assignment.
    assignment_counts = (
        partitioned.groupby("specimen_id")["hospital_id"].nunique()
    )

    assert assignment_counts.max() == 1
    assert len(partitioned) == len(df)
    assert partitioned["hospital_id"].notna().all()

    print("\nSUCCESS: Non-IID partitioning completed.")
    print("All training specimens assigned exactly once.")


if __name__ == "__main__":
    create_non_iid_partitions()
