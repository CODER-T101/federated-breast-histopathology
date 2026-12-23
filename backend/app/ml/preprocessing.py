from PIL import Image, UnidentifiedImageError
import pandas as pd
from tqdm import tqdm


from app.config import get_settings
from app.ml.paths import resolve_image_path

PROCESSED_DIR = get_settings().processed_dir
MANIFEST_PATH = PROCESSED_DIR / "breakhis_manifest.csv"
VALIDATION_REPORT = PROCESSED_DIR / "image_validation_report.csv"


def validate_images():
    df = pd.read_csv(MANIFEST_PATH)

    valid_records = []
    invalid_records = []

    print(f"Checking {len(df)} images...")

    for record in tqdm(df.to_dict("records")):
        image_path = resolve_image_path(record["image_path"])

        try:
            with Image.open(image_path) as image:
                image.verify()

            valid_records.append({
                "image_path": record["image_path"],
                "status": "valid",
            })

        except (OSError, UnidentifiedImageError, ValueError) as error:
            invalid_records.append({
                "image_path": record["image_path"],
                "status": "invalid",
                "error": str(error),
            })

    report = pd.DataFrame(valid_records + invalid_records)
    report.to_csv(VALIDATION_REPORT, index=False)

    print("\nIMAGE VALIDATION RESULTS")
    print(f"Total images: {len(df)}")
    print(f"Valid images: {len(valid_records)}")
    print(f"Invalid images: {len(invalid_records)}")
    print(f"Report: {VALIDATION_REPORT}")

    return len(valid_records), len(invalid_records)


if __name__ == "__main__":
    validate_images()
