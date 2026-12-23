
from pathlib import Path
import re
import csv


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "BreaKHis"
    / "BreaKHis_v1"
    / "histology_slides"
    / "breast"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
MANIFEST_PATH = OUTPUT_DIR / "breakhis_manifest.csv"

FILENAME_PATTERN = re.compile(
    r"^(SOB_[BM]_.+?)-(\d{2,3})X?-(\d{3})$"
)


def extract_metadata(image_path: Path) -> dict:
    match = FILENAME_PATTERN.match(image_path.stem)

    if not match:
        raise ValueError(f"Invalid filename: {image_path.name}")

    specimen_id = match.group(1)
    magnification = int(match.group(2))
    image_number = int(match.group(3))

    parts = [part.lower() for part in image_path.parts]

    if "benign" in parts:
        label = "benign"
    elif "malignant" in parts:
        label = "malignant"
    else:
        raise ValueError(f"Cannot determine class for {image_path}")

    if label not in {"benign", "malignant"}:
        raise ValueError(f"Unknown class for {image_path}")

    return {
        "image_path": str(image_path.resolve()),
        "label": label,
        "label_id": 0 if label == "benign" else 1,
        "specimen_id": specimen_id,
        "magnification": magnification,
        "image_number": image_number,
    }


def build_manifest() -> int:
    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"BreaKHis dataset not found: {DATASET_ROOT}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []

    for image_path in DATASET_ROOT.rglob("*.png"):
        rows.append(extract_metadata(image_path))

    rows.sort(
        key=lambda row: (
            row["specimen_id"],
            row["magnification"],
            row["image_number"],
        )
    )

    fieldnames = [
        "image_path",
        "label",
        "label_id",
        "specimen_id",
        "magnification",
        "image_number",
    ]

    with MANIFEST_PATH.open(
        "w", newline="", encoding="utf-8"
    ) as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Manifest created: {MANIFEST_PATH}")
    print(f"Total images: {len(rows)}")
    print(
        "Benign images:",
        sum(row["label"] == "benign" for row in rows),
    )
    print(
        "Malignant images:",
        sum(row["label"] == "malignant" for row in rows),
    )
    print(
        "Unique specimens:",
        len({row["specimen_id"] for row in rows}),
    )

    return len(rows)


if __name__ == "__main__":
    build_manifest()
