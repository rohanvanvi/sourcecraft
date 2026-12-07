"""Load and prepare the MSME vendor catalogue with Pandas."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping

import pandas as pd

from .config import DATA_PATH

REQUIRED_COLUMNS = (
    "vendor_id",
    "name",
    "category",
    "city",
    "state",
    "description",
    "capabilities",
    "certifications",
)

REQUIRED_VALUES = ("vendor_id", "name", "category", "city", "state", "description")


def load_vendors(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load, clean and validate vendor data.

    The returned frame keeps the source columns and adds ``profile_text``, the
    text that is embedded. The profile combines the vendor name and description
    with category, location, capabilities and certifications so a
    natural-language query can match on any of those facets.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Vendor data not found at {path}")

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Vendor data is missing required columns: {', '.join(missing)}")
    if df.empty:
        raise ValueError(f"Vendor data at {path} is empty.")

    for column in df.columns:
        df[column] = df[column].astype(str).str.strip()

    for column in REQUIRED_VALUES:
        blank = df[column].eq("")
        if blank.any():
            raise ValueError(
                f"Column '{column}' has {int(blank.sum())} blank value(s); "
                "all vendors need an id, name, category, location and description."
            )

    duplicated = df["vendor_id"][df["vendor_id"].duplicated()].unique().tolist()
    if duplicated:
        raise ValueError(f"Duplicate vendor_id value(s): {', '.join(duplicated)}")

    df["profile_text"] = df.apply(build_profile_text, axis=1)
    return df.reset_index(drop=True)


def build_profile_text(row: Mapping[str, str]) -> str:
    """Build the embedding text for one vendor."""
    parts = [
        f"{row['name']} — {row['category']} vendor based in "
        f"{row['city']}, {row['state']}.",
        row["description"],
    ]
    if row.get("capabilities"):
        parts.append(f"Capabilities: {row['capabilities']}.")
    if row.get("certifications"):
        parts.append(f"Certifications: {row['certifications']}.")
    return " ".join(parts)


def file_sha256(path: Path) -> str:
    """Hash a file so indexes can be invalidated when the data changes."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
