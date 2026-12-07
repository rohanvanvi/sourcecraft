"""Build, persist and reload the FAISS index and embedding artifacts."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import faiss
import numpy as np
import pandas as pd

from .config import ARTIFACT_DIR, DATA_PATH, MODEL_NAME, PIPELINE_VERSION
from .data import file_sha256, load_vendors
from .embedder import SentenceTransformerEmbedder, TextEmbedder

logger = logging.getLogger(__name__)

INDEX_FILE = "faiss.index"
EMBEDDINGS_FILE = "embeddings.npy"
VENDORS_FILE = "vendors.csv"
MANIFEST_FILE = "manifest.json"
ARTIFACT_FILES = (INDEX_FILE, EMBEDDINGS_FILE, VENDORS_FILE, MANIFEST_FILE)

ProgressCallback = Optional[Callable[[str], None]]


@dataclass
class VendorIndex:
    """In-memory view of a built index plus the data behind it."""

    df: pd.DataFrame
    embeddings: np.ndarray
    faiss_index: Any
    manifest: Dict[str, Any]
    artifact_dir: Path

    def __post_init__(self) -> None:
        if len(self.df) != self.embeddings.shape[0]:
            raise ValueError("Vendor metadata and embedding counts do not match.")
        if self.faiss_index.ntotal != len(self.df):
            raise ValueError("FAISS index and vendor metadata counts do not match.")
        if self.faiss_index.d != int(self.embeddings.shape[1]):
            raise ValueError("FAISS index and embedding dimensions do not match.")


@dataclass(frozen=True)
class IndexStatus:
    """Result of checking whether persisted artifacts can be reused."""

    ready: bool
    reason: str
    manifest: Optional[Dict[str, Any]] = None


def build_index(
    artifact_dir: Path = ARTIFACT_DIR,
    data_path: Path = DATA_PATH,
    embedder: Optional[TextEmbedder] = None,
    progress: ProgressCallback = None,
) -> VendorIndex:
    """Prepare vendor data, embed it, build FAISS and save every artifact."""
    start = time.perf_counter()
    artifact_dir = Path(artifact_dir)
    data_path = Path(data_path)

    _emit(progress, f"Loading vendor data from {data_path}")
    df = load_vendors(data_path)
    _emit(
        progress,
        f"Prepared {len(df)} vendors across {df['category'].nunique()} categories "
        f"and {df['city'].nunique()} cities",
    )

    embedder = embedder or SentenceTransformerEmbedder()
    _emit(progress, f"Embedding {len(df)} vendor profiles with {embedder.model_name}")
    embed_start = time.perf_counter()
    embeddings = embedder.encode(df["profile_text"].tolist())
    if embeddings.ndim != 2 or embeddings.shape[0] != len(df):
        raise RuntimeError(
            "Embedder returned an unexpected matrix shape: "
            f"{getattr(embeddings, 'shape', None)}"
        )

    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
    faiss.normalize_L2(embeddings)
    _emit(
        progress,
        f"Embedded in {time.perf_counter() - embed_start:.1f}s "
        f"({embeddings.shape[0]} x {embeddings.shape[1]} vectors)",
    )

    faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
    faiss_index.add(embeddings)
    _emit(progress, f"Built FAISS IndexFlatIP with {faiss_index.ntotal} vectors")

    manifest: Dict[str, Any] = {
        "format_version": 1,
        "pipeline_version": PIPELINE_VERSION,
        "model_name": embedder.model_name,
        "metric": "cosine",
        "index_type": "IndexFlatIP",
        "embedding_dim": int(embeddings.shape[1]),
        "num_vendors": int(len(df)),
        "num_categories": int(df["category"].nunique()),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_path": str(data_path.resolve()),
        "source_data_sha256": file_sha256(data_path),
        "files": {
            "index": INDEX_FILE,
            "embeddings": EMBEDDINGS_FILE,
            "vendors": VENDORS_FILE,
        },
    }

    _emit(progress, f"Saving artifacts to {artifact_dir}")
    _save_artifacts(artifact_dir, df, embeddings, faiss_index, manifest)
    _emit(
        progress,
        f"Done in {time.perf_counter() - start:.1f}s — {len(df)} vendors indexed",
    )
    return VendorIndex(df=df, embeddings=embeddings, faiss_index=faiss_index,
                       manifest=manifest, artifact_dir=artifact_dir)


def load_index(artifact_dir: Path = ARTIFACT_DIR) -> VendorIndex:
    """Load persisted embeddings, metadata and the FAISS index from disk."""
    artifact_dir = Path(artifact_dir)
    missing = [name for name in ARTIFACT_FILES
               if not (artifact_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing index artifact(s) in {artifact_dir}: {', '.join(missing)}. "
            "Run `python -m msme_vendors.cli build` first."
        )

    manifest = json.loads((artifact_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    df = pd.read_csv(
        artifact_dir / VENDORS_FILE,
        dtype=str,
        keep_default_na=False,
    )
    embeddings = np.load(artifact_dir / EMBEDDINGS_FILE, allow_pickle=False)
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
    faiss_index = faiss.read_index(str(artifact_dir / INDEX_FILE))

    if len(df) != embeddings.shape[0] or faiss_index.ntotal != len(df):
        raise ValueError(
            "Index artifacts are inconsistent (vendor, embedding and FAISS counts "
            "differ). Rebuild with `python -m msme_vendors.cli build`."
        )
    if faiss_index.d != embeddings.shape[1]:
        raise ValueError(
            "Index artifacts are inconsistent (embedding dimension mismatch). "
            "Rebuild with `python -m msme_vendors.cli build`."
        )

    return VendorIndex(
        df=df,
        embeddings=embeddings,
        faiss_index=faiss_index,
        manifest=manifest,
        artifact_dir=artifact_dir,
    )


def get_index_status(
    artifact_dir: Path = ARTIFACT_DIR,
    data_path: Path = DATA_PATH,
    model_name: str = MODEL_NAME,
) -> IndexStatus:
    """Check whether reusable artifacts exist and still match data and model."""
    artifact_dir = Path(artifact_dir)
    data_path = Path(data_path)

    missing = [name for name in ARTIFACT_FILES
               if not (artifact_dir / name).exists()]
    if missing:
        return IndexStatus(False, "Index artifacts not found; a build is required.")

    try:
        manifest = json.loads((artifact_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return IndexStatus(False, f"Index manifest is unreadable: {exc}")

    if manifest.get("format_version") != 1:
        return IndexStatus(False, "Index format is outdated; a rebuild is required.")
    if manifest.get("pipeline_version") != PIPELINE_VERSION:
        return IndexStatus(False, "Index pipeline version changed; a rebuild is required.")
    if manifest.get("model_name") != model_name:
        return IndexStatus(
            False,
            f"Index was built with '{manifest.get('model_name')}' but "
            f"'{model_name}' is configured; a rebuild is required.",
        )

    if data_path.exists():
        if file_sha256(data_path) != manifest.get("source_data_sha256"):
            return IndexStatus(False, "Vendor data changed since the index was built; "
                                      "a rebuild is required.")
    else:
        return IndexStatus(
            True,
            "Index artifacts are present; source data was not found, so the cached "
            "index will be used.",
            manifest,
        )

    return IndexStatus(
        True,
        f"Index is ready ({manifest.get('num_vendors', '?')} vendors).",
        manifest,
    )


def _save_artifacts(
    artifact_dir: Path,
    df: pd.DataFrame,
    embeddings: np.ndarray,
    faiss_index: Any,
    manifest: Dict[str, Any],
) -> None:
    """Write all files, replacing each one atomically where possible.

    The manifest is written last so a crash mid-build leaves the old manifest
    pointing at a stale/incomplete set, which the status check will reject.
    """
    artifact_dir.mkdir(parents=True, exist_ok=True)

    vendors_path = artifact_dir / VENDORS_FILE
    vendors_tmp = vendors_path.with_name(vendors_path.name + ".tmp")
    df.to_csv(vendors_tmp, index=False, encoding="utf-8")
    os.replace(vendors_tmp, vendors_path)

    embeddings_path = artifact_dir / EMBEDDINGS_FILE
    embeddings_tmp = embeddings_path.with_name(embeddings_path.name + ".tmp")
    with open(embeddings_tmp, "wb") as handle:
        np.save(handle, embeddings)
    os.replace(embeddings_tmp, embeddings_path)

    index_path = artifact_dir / INDEX_FILE
    index_tmp = index_path.with_name(index_path.name + ".tmp")
    faiss.write_index(faiss_index, str(index_tmp))
    os.replace(index_tmp, index_path)

    manifest_path = artifact_dir / MANIFEST_FILE
    manifest_tmp = manifest_path.with_name(manifest_path.name + ".tmp")
    manifest_tmp.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(manifest_tmp, manifest_path)


def _emit(progress: ProgressCallback, message: str) -> None:
    if progress is not None:
        progress(message)
    else:
        logger.debug(message)
