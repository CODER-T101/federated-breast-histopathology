import pandas as pd
from pathlib import Path

data_dir = Path("data/processed")

for suffix in ["", "_non_iid"]:
    print("\n" + "=" * 60)
    print("PARTITION:", "IID candidate" if not suffix else "NON-IID candidate")
    print("=" * 60)

    for i in range(1, 4):
        path = data_dir / f"hospital_{i}{suffix}.csv"
        df = pd.read_csv(path)

        print(f"\nHospital {i}")
        print("Images:", len(df))
        print("Specimens:", df["specimen_id"].nunique())

        print("Class distribution:")
        print(df["label"].value_counts().to_string())

        print("Class percentages:")
        print((df["label"].value_counts(normalize=True) * 100).round(2).to_string())
