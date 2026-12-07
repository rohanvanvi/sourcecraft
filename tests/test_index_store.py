import json

import numpy as np
import pandas as pd
import pytest

from msme_vendors.index_store import (
    ARTIFACT_FILES,
    MANIFEST_FILE,
    build_index,
    get_index_status,
    load_index,
)


def test_build_writes_all_artifacts(artifact_dir, fake_embedder):
    for filename in ARTIFACT_FILES:
        assert (artifact_dir / filename).exists(), filename

    manifest = json.loads((artifact_dir / MANIFEST_FILE).read_text())
    assert manifest["model_name"] == fake_embedder.model_name
    assert manifest["num_vendors"] == 6
    assert manifest["embedding_dim"] == 6
    assert manifest["metric"] == "cosine"
    assert manifest["index_type"] == "IndexFlatIP"

    embeddings = np.load(artifact_dir / "embeddings.npy")
    assert embeddings.shape == (6, 6)
    assert embeddings.dtype == np.float32
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5)

    index = load_index(artifact_dir)
    assert index.faiss_index.ntotal == 6
    assert index.faiss_index.d == 6
    assert len(index.df) == 6


def test_index_can_be_reloaded_from_disk(artifact_dir):
    index = load_index(artifact_dir)
    first = load_index(artifact_dir)

    assert index.manifest == first.manifest
    assert np.array_equal(index.embeddings, first.embeddings)
    assert index.df["vendor_id"].tolist() == first.df["vendor_id"].tolist()


def test_status_reports_ready_artifacts(artifact_dir, vendor_csv):
    status = get_index_status(artifact_dir, vendor_csv, "fake-embedder")

    assert status.ready
    assert status.manifest is not None
    assert status.manifest["num_vendors"] == 6
    assert "ready" in status.reason.lower()


def test_status_detects_changed_vendor_data(artifact_dir, vendor_csv):
    df = pd.read_csv(vendor_csv)
    extra = df.iloc[[0]].copy()
    extra.loc[:, "vendor_id"] = "V-007"
    pd.concat([df, extra], ignore_index=True).to_csv(vendor_csv, index=False)

    status = get_index_status(artifact_dir, vendor_csv, "fake-embedder")

    assert not status.ready
    assert "changed" in status.reason.lower()


def test_status_detects_model_change(artifact_dir, vendor_csv):
    status = get_index_status(artifact_dir, vendor_csv, "different-model")

    assert not status.ready
    assert "different-model" in status.reason


def test_status_detects_missing_artifacts(tmp_path, vendor_csv):
    status = get_index_status(tmp_path / "empty", vendor_csv, "fake-embedder")

    assert not status.ready
    assert "not found" in status.reason.lower()


def test_status_allows_cached_index_without_source_data(artifact_dir, vendor_csv):
    vendor_csv.unlink()

    status = get_index_status(artifact_dir, vendor_csv, "fake-embedder")

    assert status.ready
    assert "cached" in status.reason.lower()
    assert load_index(artifact_dir).faiss_index.ntotal == 6


def test_load_index_requires_artifacts(tmp_path):
    with pytest.raises(FileNotFoundError, match="Missing index artifact"):
        load_index(tmp_path / "missing")


def test_build_rejects_empty_embedding_matrix(tmp_path, vendor_csv):
    class BrokenEmbedder:
        model_name = "broken"

        def encode(self, texts):
            return np.empty((0, 0), dtype=np.float32)

    with pytest.raises(RuntimeError, match="unexpected matrix shape"):
        build_index(
            artifact_dir=tmp_path / "artifacts",
            data_path=vendor_csv,
            embedder=BrokenEmbedder(),
        )
