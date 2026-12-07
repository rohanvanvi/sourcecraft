"""Shared fixtures and a deterministic stand-in embedder for tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from msme_vendors.index_store import build_index
from msme_vendors.search import VendorSearchEngine

_KEYWORD_STEMS = ("machin", "packag", "textil", "electron", "stamp", "mould")


class FakeEmbedder:
    """Tiny keyword-count embedder so tests never load the real model."""

    model_name = "fake-embedder"

    def encode(self, texts):
        rows = []
        for text in texts:
            lowered = text.lower()
            rows.append([1.0 + lowered.count(stem) for stem in _KEYWORD_STEMS])
        matrix = np.asarray(rows, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.clip(norms, 1e-12, None)


VENDOR_ROWS = [
    {
        "vendor_id": "V-001",
        "name": "Pune Precision Works",
        "category": "CNC Machining & Precision Components",
        "city": "Pune",
        "state": "Maharashtra",
        "description": "CNC machining of aluminium brackets and shafts for industrial pumps.",
        "capabilities": "CNC turning, milling, CMM inspection",
        "certifications": "ISO 9001:2015",
    },
    {
        "vendor_id": "V-002",
        "name": "Coimbatore Aero Machining",
        "category": "CNC Machining & Precision Components",
        "city": "Coimbatore",
        "state": "Tamil Nadu",
        "description": "Five-axis machining of titanium aerospace brackets and defence parts.",
        "capabilities": "5-axis VMC, first-article inspection",
        "certifications": "AS9100D",
    },
    {
        "vendor_id": "V-003",
        "name": "Surat Packaging",
        "category": "Industrial Packaging",
        "city": "Surat",
        "state": "Gujarat",
        "description": "Corrugated packaging boxes and e-commerce mailers.",
        "capabilities": "Corrugated boxes, flexo printing",
        "certifications": "ISO 9001:2015",
    },
    {
        "vendor_id": "V-004",
        "name": "Pune Flexi Packaging",
        "category": "Industrial Packaging",
        "city": "Pune",
        "state": "Maharashtra",
        "description": "Flexible packaging pouches and roll film for food products.",
        "capabilities": "Lamination, pouches, rotogravure",
        "certifications": "ISO 22000:2018",
    },
    {
        "vendor_id": "V-005",
        "name": "Chennai Medical Moulding",
        "category": "Injection Moulding & Plastics",
        "city": "Chennai",
        "state": "Tamil Nadu",
        "description": "Clean-room injection moulding of medical device components.",
        "capabilities": "Clean-room moulding, assembly",
        "certifications": "ISO 13485:2016",
    },
    {
        "vendor_id": "V-006",
        "name": "Noida Electronics",
        "category": "PCB Assembly & Electronics",
        "city": "Noida",
        "state": "Uttar Pradesh",
        "description": "SMT PCB assembly for industrial controllers and sensors.",
        "capabilities": "SMT, THT, functional testing",
        "certifications": "ISO 9001:2015",
    },
]


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture
def vendor_csv(tmp_path):
    path = tmp_path / "vendors.csv"
    pd.DataFrame(VENDOR_ROWS).to_csv(path, index=False)
    return path


@pytest.fixture
def artifact_dir(tmp_path, vendor_csv, fake_embedder):
    path = tmp_path / "artifacts"
    build_index(
        artifact_dir=path,
        data_path=vendor_csv,
        embedder=fake_embedder,
    )
    return path


@pytest.fixture
def engine(artifact_dir, vendor_csv, fake_embedder):
    return VendorSearchEngine.from_artifacts(
        artifact_dir=artifact_dir,
        data_path=vendor_csv,
        embedder=fake_embedder,
        auto_build=False,
    )
