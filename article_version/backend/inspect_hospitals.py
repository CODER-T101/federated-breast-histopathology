import pandas as pd
from pathlib import Path

data_dir = Path("data/processed")

for i in range(1, 4):
    path = data_dir / f"hospital_{i}.csv"

    print(f"\n{'=' * 45}")
    print(f"HOSPITAL {i}")
    print(f"{'=' * 45}")

    if not path.exists():
        print("CSV NOT FOUND:", path)
        continue

    df = pd.read_csv(path)

    print("Images:", len(df))
    print("Columns:", list(df.columns))

    if "specimen_id" in df.columns:
        print("Specimens:", df["specimen_id"].nunique())

    for column in ["label", "class", "target"]:
        if column in df.columns:
            print(f"\n{column} distribution:")
            print(df[column].value_counts().to_string())
            break
