import pandas as pd
from pathlib import Path

base = Path("data/processed")

for suffix in ["", "_non_iid"]:
    print("\n", "=" * 55)
    print("CHECKING:", suffix or "IID candidate")
    print("=" * 55)

    hospitals = {}

    for i in range(1, 4):
        df = pd.read_csv(base / f"hospital_{i}{suffix}.csv")
        hospitals[i] = set(df["specimen_id"].astype(str))

    for a, b in [(1, 2), (1, 3), (2, 3)]:
        overlap = hospitals[a] & hospitals[b]
        print(f"Hospital {a} vs {b}: {len(overlap)} overlapping specimens")

    all_ids = set.union(*hospitals.values())
    print("Total unique specimens:", len(all_ids))
    print("Hospital specimen counts:", {
        k: len(v) for k, v in hospitals.items()
    })
