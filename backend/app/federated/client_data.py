"""Where a hospital client gets its training data from.

* ``--data-dir`` (preferred): the hospital's own isolated folder from the
  simulated network. Its identity and partition come from ``hospital.json``
  and it can only read images inside that folder.
* ``--hospital-id`` alone (legacy): the shared ``data/processed`` partition
  CSVs written by ``python -m app.ml.partitions``.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from app.config import get_settings, normalize_partition
from app.simulation.network import load_local_data, read_info


@dataclass
class ClientData:
    hospital_id: int
    name: str
    partition: str
    data: pd.DataFrame | Path
    source: str


def add_client_arguments(parser) -> None:
    parser.add_argument("--data-dir", type=Path, default=os.environ.get("FBCA_HOSPITAL_DATA_DIR"),
                        help="This hospital's own folder in the simulated network.")
    parser.add_argument("--hospital-id", type=int, help="Legacy: id in data/processed partitions.")
    parser.add_argument("--partition", default=None, help="Legacy: partition of the shared CSVs.")


def resolve_client_data(data_dir: Path | None, hospital_id: int | None, partition: str | None) -> ClientData:
    if data_dir is not None:
        info = read_info(data_dir)
        return ClientData(
            hospital_id=int(info["id"]),
            name=info.get("name", f"Hospital {info['id']}"),
            partition=normalize_partition(info["partition"]),
            data=load_local_data(data_dir),
            source=f"own folder {Path(data_dir).resolve()}",
        )

    if hospital_id is None:
        raise SystemExit("Give --data-dir (simulated network) or --hospital-id (shared partitions).")
    settings = get_settings()
    partition = normalize_partition(partition or "iid")
    _check_partition_count(settings)
    if not 1 <= hospital_id <= settings.num_hospitals:
        raise SystemExit(f"--hospital-id must be between 1 and {settings.num_hospitals}.")
    csv_path = settings.hospital_csv(hospital_id, partition)
    if not csv_path.exists():
        raise FileNotFoundError(f"Hospital dataset not found: {csv_path}. Run: python -m app.ml.partitions")
    return ClientData(hospital_id, f"Hospital {hospital_id}", partition, csv_path, f"shared CSV {csv_path}")


def _check_partition_count(settings) -> None:
    """Refuse partition files written for a different number of hospitals."""
    info_path = settings.processed_dir / "partitions_info.json"
    try:
        written_for = json.loads(info_path.read_text(encoding="utf-8"))["num_hospitals"]
    except (OSError, KeyError, json.JSONDecodeError):
        return
    if written_for != settings.num_hospitals:
        raise SystemExit(
            f"The partition files are for {written_for} hospitals but FBCA_NUM_HOSPITALS="
            f"{settings.num_hospitals}. Rerun: python -m app.ml.partitions"
        )
