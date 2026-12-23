import pyarrow.parquet as pq
from pathlib import Path
from collections import Counter
from PIL import Image
from io import BytesIO

PARQUET = Path(r"C:\Users\admin\Downloads\test-00000-of-00001.parquet")

OUTPUT = Path(
    r"E:\Projects\FederatedBreastCancerAI\data\external\hf_breast_histopathology"
)

LABEL_NAMES = {
    0: "IDC_negative",
    1: "IDC_positive",
}

for name in LABEL_NAMES.values():
    (OUTPUT / name).mkdir(parents=True, exist_ok=True)

parquet = pq.ParquetFile(PARQUET)

counts = Counter()
invalid = 0
total = parquet.metadata.num_rows

print(f"Extracting {total:,} images...")

for batch_number, batch in enumerate(
    parquet.iter_batches(batch_size=500), start=1
):
    for row in batch.to_pylist():
        label = row["label"]
        image_data = row["image"]["bytes"]
        original_path = row["image"]["path"]

        if label not in LABEL_NAMES or not image_data:
            invalid += 1
            continue

        try:
            with Image.open(BytesIO(image_data)) as image:
                image = image.convert("RGB")

                # Use original filename, with a unique prefix.
                filename = f"{counts[label]:06d}_{Path(original_path).name}"
                destination = OUTPUT / LABEL_NAMES[label] / filename

                image.save(destination, format="PNG")
                counts[label] += 1

        except Exception as exc:
            invalid += 1
            print(f"Skipped {original_path}: {exc}")

    print(f"Processed batch {batch_number} | {sum(counts.values()):,}/{total:,}")

print("\n========== EXTRACTION COMPLETE ==========")
print("IDC-negative:", counts[0])
print("IDC-positive:", counts[1])
print("Invalid/skipped:", invalid)
print("Total extracted:", sum(counts.values()))
print("Output:", OUTPUT)
