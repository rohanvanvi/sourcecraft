"""Hybrid semantic + category/location ranking over the FAISS index."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import (
    ARTIFACT_DIR,
    DATA_PATH,
    DEFAULT_TOP_K,
    MODEL_NAME,
    SearchWeights,
)
from .embedder import SentenceTransformerEmbedder, TextEmbedder
from .index_store import VendorIndex, build_index, get_index_status, load_index

# Normalise common spelling variants so category filters behave as users expect.
_SPELLING_FIXES = (
    (r"\bmould", "mold"),
    (r"\banodis", "anodiz"),
    (r"\bcolour", "color"),
    (r"\bfibre", "fiber"),
)

_LOCATION_ALIASES = {
    "bangalore": "bengaluru",
    "bombay": "mumbai",
    "calcutta": "kolkata",
    "cochin": "kochi",
    "gurgaon": "gurugram",
    "madras": "chennai",
}


@dataclass(frozen=True)
class SearchHit:
    """One ranked vendor result with its score breakdown."""

    rank: int
    vendor_id: str
    name: str
    category: str
    city: str
    state: str
    description: str
    capabilities: str
    certifications: str
    semantic_score: float
    category_score: Optional[float]
    location_score: Optional[float]
    score: float


@dataclass(frozen=True)
class SearchTrace:
    """Measured pipeline timings and candidate counts for one search."""

    embedding_ms: float
    retrieval_ms: float
    rerank_ms: float
    total_ms: float
    candidate_pool: int
    matched_candidates: int
    weights: Dict[str, float]
    top_k: int


class VendorSearchEngine:
    """Ranks vendors by semantic similarity plus optional metadata boosts.

    FAISS retrieves a candidate pool with cosine similarity; category and
    location signals are then blended in and the pool is re-sorted. Filtering
    with ``strict=True`` keeps only vendors that match the supplied metadata.
    """

    def __init__(
        self,
        index: VendorIndex,
        embedder: TextEmbedder,
        weights: Optional[SearchWeights] = None,
    ) -> None:
        self.index = index
        self.df = index.df
        self.embeddings = index.embeddings
        self.faiss_index = index.faiss_index
        self.manifest = index.manifest
        self.artifact_dir = index.artifact_dir
        self.embedder = embedder
        self.weights = weights or SearchWeights()
        self._records = self.df.to_dict(orient="records")
        self._by_id = {str(row["vendor_id"]): row for row in self._records}

    @classmethod
    def from_artifacts(
        cls,
        artifact_dir: Optional[Path] = None,
        data_path: Optional[Path] = None,
        model_name: Optional[str] = None,
        embedder: Optional[TextEmbedder] = None,
        auto_build: bool = True,
        force_build: bool = False,
        progress=None,
        weights: Optional[SearchWeights] = None,
    ) -> "VendorSearchEngine":
        """Load saved artifacts, rebuilding automatically if absent or stale."""
        artifact_dir = Path(artifact_dir) if artifact_dir else ARTIFACT_DIR
        data_path = Path(data_path) if data_path else DATA_PATH
        model_name = model_name or MODEL_NAME
        embedder = embedder or SentenceTransformerEmbedder(model_name)

        status = get_index_status(
            artifact_dir=artifact_dir,
            data_path=data_path,
            model_name=getattr(embedder, "model_name", model_name),
        )
        if force_build or not status.ready:
            if not auto_build:
                raise FileNotFoundError(
                    f"{status.reason} Rebuild with "
                    "`python -m msme_vendors.cli build`."
                )
            build_index(
                artifact_dir=artifact_dir,
                data_path=data_path,
                embedder=embedder,
                progress=progress,
            )

        index = load_index(artifact_dir)
        return cls(index=index, embedder=embedder, weights=weights)

    @property
    def vendor_count(self) -> int:
        return len(self.df)

    @property
    def embedding_dim(self) -> int:
        return int(self.embeddings.shape[1])

    def info(self) -> Dict[str, Any]:
        return {
            "model": self.manifest.get("model_name"),
            "vendors": self.vendor_count,
            "embedding_dim": self.embedding_dim,
            "index_type": "FAISS IndexFlatIP (cosine)",
            "created_at": self.manifest.get("created_at"),
            "artifact_dir": str(self.artifact_dir),
        }

    def facets(self) -> Dict[str, List[str]]:
        return {
            "categories": sorted(self.df["category"].unique().tolist()),
            "cities": sorted(self.df["city"].unique().tolist()),
            "states": sorted(self.df["state"].unique().tolist()),
        }

    def get_vendor(self, vendor_id: str) -> Optional[Dict[str, str]]:
        record = self._by_id.get(str(vendor_id))
        if record is None:
            return None
        return {key: value for key, value in record.items() if key != "profile_text"}

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        category: Optional[str] = None,
        location: Optional[str] = None,
        strict: bool = False,
    ) -> List[SearchHit]:
        """Return the best vendor matches for a natural-language query."""
        hits, _trace = self.search_with_trace(
            query=query,
            top_k=top_k,
            category=category,
            location=location,
            strict=strict,
        )
        return hits

    def search_with_trace(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        category: Optional[str] = None,
        location: Optional[str] = None,
        strict: bool = False,
    ) -> Tuple[List[SearchHit], SearchTrace]:
        """Return ranked hits plus measured stage timings and pool stats."""
        started = time.perf_counter()

        query = (query or "").strip()
        if not query:
            raise ValueError("Query must not be empty.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if not self._records:
            trace = SearchTrace(
                embedding_ms=0.0,
                retrieval_ms=0.0,
                rerank_ms=0.0,
                total_ms=0.0,
                candidate_pool=0,
                matched_candidates=0,
                weights={"semantic": self.weights.semantic},
                top_k=top_k,
            )
            return [], trace

        top_k = min(int(top_k), self.vendor_count)
        category = (category or "").strip() or None
        location = (location or "").strip() or None
        strict = bool(strict)

        active_weights = {"semantic": self.weights.semantic}
        if category is not None:
            active_weights["category"] = self.weights.category
        if location is not None:
            active_weights["location"] = self.weights.location

        embed_started = time.perf_counter()
        query_vector = np.ascontiguousarray(
            self.embedder.encode([query]), dtype=np.float32
        )
        if (
            query_vector.ndim != 2
            or query_vector.shape[0] != 1
            or query_vector.shape[1] != self.faiss_index.d
        ):
            raise RuntimeError(
                "Query embedding shape does not match the FAISS index "
                f"({getattr(query_vector, 'shape', None)} vs "
                f"dimension {self.faiss_index.d})."
            )
        norms = np.linalg.norm(query_vector, axis=1, keepdims=True)
        query_vector = query_vector / np.clip(norms, 1e-12, None)
        embed_finished = time.perf_counter()

        strict_filters = strict and (category is not None or location is not None)
        fetch_k = (
            self.vendor_count
            if strict_filters
            else min(self.vendor_count, max(top_k * 10, 50))
        )
        retrieval_started = time.perf_counter()
        similarities, indices = self.faiss_index.search(query_vector, fetch_k)
        retrieval_finished = time.perf_counter()

        rerank_started = time.perf_counter()
        scored = []
        for raw_index, raw_similarity in zip(indices[0], similarities[0]):
            index = int(raw_index)
            if index < 0:
                continue

            record = self._records[index]
            category_score = (
                category_match_score(record["category"], category)
                if category is not None
                else None
            )
            location_score = (
                location_match_score(record["city"], record["state"], location)
                if location is not None
                else None
            )

            if strict_filters:
                if category is not None and not category_score:
                    continue
                if location is not None and not location_score:
                    continue

            semantic_score = float(np.clip(raw_similarity, 0.0, 1.0))
            final_score = self._blend(
                semantic_score, category_score, location_score
            )
            scored.append(
                (final_score, semantic_score, category_score, location_score, index)
            )

        scored.sort(
            key=lambda item: (
                -item[0],
                -item[1],
                self._records[item[4]]["name"].lower(),
            )
        )

        hits: List[SearchHit] = []
        for rank, (final, semantic, cat, loc, index) in enumerate(
            scored[:top_k], start=1
        ):
            record = self._records[index]
            hits.append(
                SearchHit(
                    rank=rank,
                    vendor_id=record["vendor_id"],
                    name=record["name"],
                    category=record["category"],
                    city=record["city"],
                    state=record["state"],
                    description=record["description"],
                    capabilities=record["capabilities"],
                    certifications=record["certifications"],
                    semantic_score=round(semantic, 6),
                    category_score=None if cat is None else round(cat, 6),
                    location_score=None if loc is None else round(loc, 6),
                    score=round(final, 6),
                )
            )
        rerank_finished = time.perf_counter()

        trace = SearchTrace(
            embedding_ms=round((embed_finished - embed_started) * 1000, 2),
            retrieval_ms=round((retrieval_finished - retrieval_started) * 1000, 2),
            rerank_ms=round((rerank_finished - rerank_started) * 1000, 2),
            total_ms=round((rerank_finished - started) * 1000, 2),
            candidate_pool=fetch_k,
            matched_candidates=len(scored),
            weights=active_weights,
            top_k=top_k,
        )
        return hits, trace

    def _blend(
        self,
        semantic_score: float,
        category_score: Optional[float],
        location_score: Optional[float],
    ) -> float:
        components = [(semantic_score, self.weights.semantic)]
        if category_score is not None:
            components.append((category_score, self.weights.category))
        if location_score is not None:
            components.append((location_score, self.weights.location))
        total_weight = sum(weight for _, weight in components)
        if total_weight <= 0:
            return semantic_score
        return sum(score * weight for score, weight in components) / total_weight


def category_match_score(
    vendor_category: Any, query_category: Any
) -> Optional[float]:
    """Score a category preference/filter from 0 to 1."""
    if query_category is None:
        return None
    query = _normalise(query_category)
    if not query:
        return None
    vendor = _normalise(vendor_category)
    if not vendor:
        return 0.0
    if vendor == query:
        return 1.0

    vendor_tokens = set(vendor.split())
    query_tokens = set(query.split())
    if query_tokens <= vendor_tokens:
        return 0.85
    if vendor_tokens <= query_tokens:
        return 0.75
    if query_tokens and len(query_tokens & vendor_tokens) / len(query_tokens) >= 0.5:
        return 0.5
    return 0.0


def location_match_score(
    city: Any, state: Any, query_location: Any
) -> Optional[float]:
    """Score a city/state preference/filter from 0 to 1."""
    if query_location is None:
        return None
    query = _normalise_location(query_location)
    if not query:
        return None

    city_norm = _normalise(city)
    state_norm = _normalise(state)
    if query == city_norm or query == state_norm:
        return 1.0

    location_tokens = set(city_norm.split()) | set(state_norm.split())
    query_tokens = set(query.split())
    if query_tokens and query_tokens <= location_tokens:
        return 0.9

    combined = f"{city_norm} {state_norm}"
    if query in combined or combined in query:
        return 0.8
    return 0.0


def _normalise(value: Any) -> str:
    text = str(value or "").lower().replace("&", " and ")
    for pattern, replacement in _SPELLING_FIXES:
        text = re.sub(pattern, replacement, text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def _normalise_location(value: Any) -> str:
    tokens = [
        _LOCATION_ALIASES.get(token, token)
        for token in _normalise(value).split()
    ]
    return " ".join(tokens)
