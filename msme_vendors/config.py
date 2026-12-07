"""Central configuration for the MSME vendor matching prototype."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _env_path(name: str, default: Path) -> Path:
    """Return a path from the environment, resolved against the cwd."""
    value = os.getenv(name)
    return Path(value).expanduser().resolve() if value else default


DATA_PATH = _env_path("MSME_DATA_PATH", PROJECT_ROOT / "data" / "vendors.csv")
ARTIFACT_DIR = _env_path("MSME_ARTIFACT_DIR", PROJECT_ROOT / "artifacts")
MODEL_NAME = os.getenv("MSME_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")

DEFAULT_TOP_K = 5
MAX_TOP_K = 50
PIPELINE_VERSION = 1


@dataclass(frozen=True)
class SearchWeights:
    """Weights used to blend semantic similarity with metadata signals.

    Weights are renormalised at query time over the components that were
    actually requested (for example, no category weight is applied when the
    caller did not provide a category).
    """

    semantic: float = 0.70
    category: float = 0.20
    location: float = 0.10

    def __post_init__(self) -> None:
        for name in ("semantic", "category", "location"):
            if getattr(self, name) < 0:
                raise ValueError(f"Search weight '{name}' must be non-negative.")
        if self.semantic + self.category + self.location <= 0:
            raise ValueError("At least one search weight must be positive.")
