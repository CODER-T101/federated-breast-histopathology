"""Build a simulated hospital network in which each hospital holds only its
own data.

    simulation/
      network.json                    who is in the network (counts only)
      server/validation.csv, images/  the coordinator's validation patients
      hospital_1/hospital.json        hospital 1's identity and counts
      hospital_1/data.csv, images/    hospital 1's patients and nothing else
      hospital_2/...

Every path in a hospital's ``data.csv`` is relative to that hospital's own
folder, and ``load_local_data`` refuses any path that leaves it. A hospital
process or container is given only its own folder, so it cannot read another
hospital's images. Images are hard-linked from the raw dataset where
possible (no extra disk space), otherwise copied.

Patients are assigned to hospitals by ``app.ml.partitions`` (iid,
label_skew or feature_skew), always as whole patients.

    python -m app.simulation.network --hospitals 4 --partition iid
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from app.config import PARTITION_ALIASES, PARTITIONS, get_settings, normalize_partition
from app.ml.checkpoints import write_json
from app.ml.partitions import partition_patients
from app.ml.paths import resolve_image_path
from app.ml.torch_dataset import read_split

NETWORK_FILE = "network.json"
HOSPITAL_FILE = "hospital.json"
HOSPITAL_DATA = "data.csv"
SERVER_FOLDER = "server"
SERVER_DATA = "validation.csv"
COLUMNS = ["image_path", "label", "label_id", "patient_id", "specimen_id", "magnification", "image_number"]
MAX_HOSPITALS = 10


def hospital_folder(hospital_id: int) -> str:
    return f"hospital_{hospital_id}"


def _fingerprint(path: Path) -> str:
    """Identifies the training split a network was built from."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _summary(frame: pd.DataFrame) -> dict:
    by_label = frame.groupby("label")
    return {
        "patients": int(frame["patient_id"].nunique()),
        "slides": int(frame["specimen_id"].nunique()),
        "images": int(len(frame)),
        "patients_by_class": {k: int(v) for k, v in by_label["patient_id"].nunique().items()},
        "slides_by_class": {k: int(v) for k, v in by_label["specimen_id"].nunique().items()},
    }


def _place(source: Path, target: Path) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
        return "hardlink"
    except OSError:
        shutil.copy2(source, target)
        return "copy"


def _materialise(frame: pd.DataFrame, folder: Path, csv_name: str) -> set[str]:
    """Put ``frame``'s images under ``folder/images`` and write its CSV."""
    methods = set()
    rows = frame[[c for c in COLUMNS if c in frame.columns]].copy()
    local_paths = []
    for source, specimen in zip(rows["image_path"], rows["specimen_id"]):
        source = resolve_image_path(source)
        if not source.is_file():
            raise FileNotFoundError(f"Image missing from the raw dataset: {source}")
        relative = Path("images") / str(specimen) / source.name
        methods.add(_place(source, folder / relative))
        local_paths.append(relative.as_posix())
    rows["image_path"] = local_paths
    rows.to_csv(folder / csv_name, index=False)
    return methods


def _remove_network(root: Path) -> None:
    """Delete a previously built network, and only that."""
    if not root.exists():
        return
    if not (root / NETWORK_FILE).is_file() and any(root.iterdir()):
        raise RuntimeError(
            f"{root} exists but is not a simulated network; refusing to delete it. "
            "Choose another FBCA_SIMULATION_DIR."
        )
    shutil.rmtree(root)


def build_network(
    num_hospitals: int,
    partition: str,
    names: list[str] | None = None,
    root: Path | None = None,
    seed: int | None = None,
) -> dict:
    settings = get_settings()
    partition = normalize_partition(partition)
    root = Path(root or settings.simulation_dir)
    seed = settings.seed if seed is None else seed
    if not 1 <= num_hospitals <= MAX_HOSPITALS:
        raise ValueError(f"Choose between 1 and {MAX_HOSPITALS} hospitals.")

    train_csv = settings.split_csv("train")
    train = read_split(train_csv)
    validation = read_split(settings.split_csv("validation"))
    partitioned = partition_patients(train, partition, num_hospitals, seed)
    names = _names(names, num_hospitals)

    staging = root.with_name(root.name + ".building")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    methods: set[str] = set()
    hospitals = []
    for hospital_id in range(1, num_hospitals + 1):
        folder = staging / hospital_folder(hospital_id)
        frame = partitioned[partitioned["hospital_id"] == hospital_id]
        methods |= _materialise(frame, folder, HOSPITAL_DATA)
        info = {
            "id": hospital_id,
            "name": names[hospital_id - 1],
            "folder": hospital_folder(hospital_id),
            "partition": partition,
            **_summary(frame),
        }
        write_json(folder / HOSPITAL_FILE, info)
        hospitals.append(info)

    server_folder = staging / SERVER_FOLDER
    methods |= _materialise(validation, server_folder, SERVER_DATA)

    network = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "partition": partition,
        "num_hospitals": num_hospitals,
        "seed": seed,
        "split_version": settings.split_version,
        "holdout_fold": settings.holdout_fold,
        "train_fingerprint": _fingerprint(train_csv),
        "storage": "hardlink" if methods == {"hardlink"} else "copy",
        "hospitals": hospitals,
        "server": {"folder": SERVER_FOLDER, "role": "validation", **_summary(validation)},
    }
    write_json(staging / NETWORK_FILE, network)

    _remove_network(root)
    staging.rename(root)
    return network


def _names(names: list[str] | None, count: int) -> list[str]:
    given = [str(n).strip() for n in (names or []) if str(n).strip()]
    return [given[i] if i < len(given) else f"Hospital {i + 1}" for i in range(count)]


def load_network(root: Path | None = None) -> dict | None:
    path = Path(root or get_settings().simulation_dir) / NETWORK_FILE
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def network_is_current(network: dict | None, num_hospitals: int, partition: str) -> bool:
    settings = get_settings()
    if not network:
        return False
    try:
        fingerprint = _fingerprint(settings.split_csv("train"))
    except OSError:
        return False
    return (
        network.get("num_hospitals") == num_hospitals
        and network.get("partition") == normalize_partition(partition)
        and network.get("seed") == settings.seed
        and network.get("train_fingerprint") == fingerprint
    )


def ensure_network(
    num_hospitals: int,
    partition: str,
    names: list[str] | None = None,
    root: Path | None = None,
) -> tuple[dict, bool]:
    """Reuse the existing network if it matches; otherwise rebuild it.

    Returns the network and whether it was rebuilt. Hospital names are
    metadata, so changing only the names does not copy any images. With
    ``names=None`` the existing names are kept; an empty list resets them to
    "Hospital 1", "Hospital 2", ...
    """
    root = Path(root or get_settings().simulation_dir)
    network = load_network(root)
    if not network_is_current(network, num_hospitals, partition):
        return build_network(num_hospitals, partition, names, root), True

    if names is not None:
        wanted = _names(names, num_hospitals)
        if [h["name"] for h in network["hospitals"]] != wanted:
            for hospital, name in zip(network["hospitals"], wanted):
                hospital["name"] = name
                info_path = root / hospital["folder"] / HOSPITAL_FILE
                info = json.loads(info_path.read_text(encoding="utf-8"))
                write_json(info_path, {**info, "name": name})
            write_json(root / NETWORK_FILE, network)
    return network, False


def read_info(data_dir: Path) -> dict:
    path = Path(data_dir) / HOSPITAL_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Build the network: python -m app.simulation.network")
    return json.loads(path.read_text(encoding="utf-8"))


def load_local_data(data_dir: Path, csv_name: str = HOSPITAL_DATA) -> pd.DataFrame:
    """Read a hospital's (or the server's) own data, enforcing isolation.

    Image paths are resolved inside ``data_dir``; any path that points
    outside it is rejected, so a participant can only ever train on the
    files in its own folder.
    """
    data_dir = Path(data_dir).resolve()
    frame = read_split(data_dir / csv_name)
    resolved = []
    for value in frame["image_path"]:
        path = (data_dir / str(value)).resolve()
        if not path.is_relative_to(data_dir):
            raise PermissionError(
                f"{data_dir / csv_name} refers to {value}, which is outside the "
                "participant's own folder."
            )
        resolved.append(str(path))
    frame = frame.copy()
    frame["image_path"] = resolved
    return frame


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Build the simulated hospital network.")
    parser.add_argument("--hospitals", type=int, default=settings.num_hospitals)
    parser.add_argument("--partition", default="iid", choices=PARTITIONS + tuple(PARTITION_ALIASES))
    parser.add_argument("--names", default="", help="Comma-separated hospital names.")
    args = parser.parse_args()

    network = build_network(args.hospitals, args.partition, args.names.split(","))
    print(f"Simulated network in {settings.simulation_dir} "
          f"({network['partition']}, images stored as {network['storage']}s)\n")
    for hospital in network["hospitals"] + [{"name": "Coordinator (validation)", **network["server"]}]:
        classes = hospital["patients_by_class"]
        print(f"  {hospital['name']:<28} {hospital['folder']:<12} patients={hospital['patients']:>3} "
              f"(benign {classes.get('benign', 0)}, malignant {classes.get('malignant', 0)}) "
              f"slides={hospital['slides']:>3} images={hospital['images']:>5}")


if __name__ == "__main__":
    main()
