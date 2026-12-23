
from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TRAIN_PATH = PROCESSED_DIR / "train.csv"

HOSPITALS = [
    "hospital_1",
    "hospital_2",
    "hospital_3",
]

RANDOM_STATE = 42


def create_iid_partitions():
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"Training CSV not found: {TRAIN_PATH}")

    df = pd.read_csv(TRAIN_PATH)

    # One record per specimen.
    specimens = (
        df[["specimen_id", "label"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    # Distribute each class proportionally across hospitals.
    assignments = []

    for label, group in specimens.groupby("label"):
        group = group.sample(
            frac=1,
            random_state=RANDOM_STATE,
        ).reset_index(drop=True)

        for index, (_, row) in enumerate(group.iterrows()):
            assignments.append({
                "specimen_id": row["specimen_id"],
                "hospital_id": HOSPITALS[index % len(HOSPITALS)],
                "label": label,
            })

    assignment_df = pd.DataFrame(assignments)

    # Attach hospital assignments to all images.
    partitioned = df.merge(
        assignment_df[["specimen_id", "hospital_id"]],
        on="specimen_id",
        how="left",
        validate="many_to_one",
    )

    for hospital_id in HOSPITALS:
        hospital_df = partitioned[
            partitioned["hospital_id"] == hospital_id
        ].copy()

        output_path = PROCESSED_DIR / f"{hospital_id}.csv"
        hospital_df.to_csv(output_path, index=False)

        print(f"\n{hospital_id.upper()}")
        print(f"Specimens: {hospital_df['specimen_id'].nunique()}")
        print(f"Images: {len(hospital_df)}")
        print(
            hospital_df.groupby("label")["specimen_id"]
            .nunique()
            .to_string()
        )
        print(f"Saved: {output_path}")

    # Verify specimen isolation.
    assignments_per_specimen = (
        partitioned.groupby("specimen_id")["hospital_id"].nunique()
    )

    assert assignments_per_specimen.max() == 1
    assert len(partitioned) == len(df)
    assert partitioned["hospital_id"].notna().all()

    print("\nSUCCESS: Stratified IID partitioning completed.")
    print("Every specimen belongs to exactly one hospital.")


if __name__ == "__main__":
    create_iid_partitions()
