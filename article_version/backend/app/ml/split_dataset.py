
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[3]

MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "processed" / "breakhis_manifest.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

RANDOM_STATE = 42
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15


def split_dataset():
    df = pd.read_csv(MANIFEST_PATH)

    # Each specimen must have exactly one class label.
    label_counts = df.groupby("specimen_id")["label"].nunique()

    if (label_counts > 1).any():
        raise ValueError("A specimen has multiple class labels.")

    # One row per specimen for stratified splitting.
    specimens = (
        df[["specimen_id", "label"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    # First separate the test specimens.
    train_val, test = train_test_split(
        specimens,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=specimens["label"],
    )

    # Split the remaining specimens into train and validation.
    relative_val_size = VALIDATION_SIZE / (1 - TEST_SIZE)

    train, validation = train_test_split(
        train_val,
        test_size=relative_val_size,
        random_state=RANDOM_STATE,
        stratify=train_val["label"],
    )

    splits = {
        "train": train,
        "validation": validation,
        "test": test,
    }

    # Expand specimen assignments back to image-level rows.
    for split_name, split_specimens in splits.items():
        specimen_ids = set(split_specimens["specimen_id"])

        split_df = df[df["specimen_id"].isin(specimen_ids)].copy()

        split_df.to_csv(
            OUTPUT_DIR / f"{split_name}.csv",
            index=False,
        )

        print(f"\n{split_name.upper()}")
        print(f"Specimens: {len(split_specimens)}")
        print(f"Images: {len(split_df)}")
        print(split_specimens["label"].value_counts().to_string())

    # Explicit leakage check.
    train_ids = set(train["specimen_id"])
    val_ids = set(validation["specimen_id"])
    test_ids = set(test["specimen_id"])

    assert not (train_ids & val_ids)
    assert not (train_ids & test_ids)
    assert not (val_ids & test_ids)

    print("\nSUCCESS: No specimen leakage detected.")


if __name__ == "__main__":
    split_dataset()
