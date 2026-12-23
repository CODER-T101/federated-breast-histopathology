"""Portable image paths and patient identifiers for BreaKHis."""
from __future__ import annotations

import os
import re
from pathlib import Path, PureWindowsPath

from app.config import get_settings

# BreaKHis file stem: SOB_<B|M>_<TYPE>-<YY>-<PATIENT><SLIDE>-<MAG>-<NNN>
#   e.g. SOB_B_TA-14-16184CD-100-007
# The specimen (slide) id is "SOB_B_TA-14-16184CD"; the patient id is
# "14-16184". One patient can have several slides, sometimes of different
# tumour types, so all splitting must be done by patient.
PATIENT_PATTERN = re.compile(r"^SOB_[BM]_[A-Z]+-(\d+-\d+)")


def patient_id_from_specimen(specimen_id: str) -> str:
    match = PATIENT_PATTERN.match(str(specimen_id))
    if not match:
        raise ValueError(f"Cannot parse patient id from specimen {specimen_id!r}")
    return match.group(1)


def to_relative_path(image_path: Path) -> str:
    """Store image paths relative to the project root, with forward slashes."""
    root = get_settings().project_root.resolve()
    return Path(image_path).resolve().relative_to(root).as_posix()


def resolve_image_path(image_path: str | os.PathLike) -> Path:
    """Turn a manifest path into a readable path on this machine.

    Accepts project-relative paths (current format) as well as absolute
    Windows paths written by older manifests, which are translated to
    ``/mnt/<drive>/...`` when running under WSL/Linux.
    """
    text = str(image_path)
    windows = PureWindowsPath(text)

    if windows.drive and os.name != "nt":
        drive = windows.drive.rstrip(":").lower()
        return Path("/mnt", drive, *windows.parts[1:])

    path = Path(text)
    if path.is_absolute():
        return path

    return get_settings().project_root / path
