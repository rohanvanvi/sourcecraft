"""FastAPI service exposing semantic vendor search."""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .config import DEFAULT_TOP_K, MAX_TOP_K
from .search import SearchHit, SearchTrace as EngineSearchTrace, VendorSearchEngine

logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parent / "web"

EngineFactory = Callable[[], VendorSearchEngine]


def _default_engine_factory() -> VendorSearchEngine:
    """Load (or build) the default index, logging any rebuild progress."""
    return VendorSearchEngine.from_artifacts(progress=logger.info)


def _warm_embedder(engine: VendorSearchEngine) -> None:
    """Load the encoder in the background so the first search feels instant."""
    warm_up = getattr(engine.embedder, "warm_up", None)
    if not callable(warm_up):
        return
    try:
        warm_up()
        logger.info("Embedding model warmed up and ready.")
    except Exception:  # pragma: no cover - warm-up is best effort
        logger.warning(
            "Embedding warm-up failed; the first search may be slower.",
            exc_info=True,
        )

class SearchRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        description="What you need in natural language.",
        examples=["CNC machining of aerospace brackets"],
    )
    top_k: int = Field(DEFAULT_TOP_K, ge=1, le=MAX_TOP_K)
    category: Optional[str] = Field(
        None, description="Preferred or required vendor category."
    )
    location: Optional[str] = Field(
        None, description="Preferred or required city/state."
    )
    strict: bool = Field(
        False,
        description="When true, category/location become hard filters.",
    )


class VendorHit(BaseModel):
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
    category_score: Optional[float] = None
    location_score: Optional[float] = None
    score: float

    @classmethod
    def from_hit(cls, hit: SearchHit) -> "VendorHit":
        return cls(**asdict(hit))


class SearchTraceResponse(BaseModel):
    embedding_ms: float
    retrieval_ms: float
    rerank_ms: float
    total_ms: float
    candidate_pool: int
    matched_candidates: int
    weights: Dict[str, float]
    top_k: int


class SearchResponse(BaseModel):
    query: str
    top_k: int
    count: int
    results: List[VendorHit]
    trace: Optional[SearchTraceResponse] = None


class VendorDetail(BaseModel):
    vendor_id: str
    name: str
    category: str
    city: str
    state: str
    description: str
    capabilities: str = ""
    certifications: str = ""


class FacetsResponse(BaseModel):
    categories: List[str]
    cities: List[str]
    states: List[str]


class HealthResponse(BaseModel):
    status: str
    model: Optional[str]
    vendors: int
    embedding_dim: int
    index_type: str
    created_at: Optional[str] = None


def create_app(engine_factory: Optional[EngineFactory] = None) -> FastAPI:
    """Create the API app, optionally injecting an engine (used in tests)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        factory = engine_factory or _default_engine_factory
        app.state.engine = None
        logger.info("Loading MSME vendor search index...")
        engine = factory()
        app.state.engine = engine
        logger.info("Search index ready with %s vendors.", engine.vendor_count)
        if engine_factory is None:
            threading.Thread(
                target=_warm_embedder,
                args=(engine,),
                name="msme-embedder-warmup",
                daemon=True,
            ).start()
        yield
        app.state.engine = None

    app = FastAPI(
        title="MSME Vendor Matching API",
        description=(
            "Semantic vendor discovery over a sample MSME catalogue. "
            "Matches are ranked with all-MiniLM-L6-v2 embeddings and FAISS, "
            "with optional category and location boosts or filters."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def ui():
        return FileResponse(
            WEB_DIR / "index.html",
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/api", tags=["system"])
    def api_info():
        return {
            "service": "MSME Vendor Matching API",
            "version": __version__,
            "docs": "/docs",
            "endpoints": [
                "/search",
                "/vendors/{vendor_id}",
                "/facets",
                "/health",
            ],
        }

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(engine: VendorSearchEngine = Depends(_get_engine)):
        info = engine.info()
        return HealthResponse(
            status="ok",
            model=info["model"],
            vendors=info["vendors"],
            embedding_dim=info["embedding_dim"],
            index_type=info["index_type"],
            created_at=info["created_at"],
        )

    @app.get("/search", response_model=SearchResponse, tags=["search"])
    def search_get(
        q: str = Query(..., min_length=1, description="Natural-language query."),
        top_k: int = Query(DEFAULT_TOP_K, ge=1, le=MAX_TOP_K),
        category: Optional[str] = Query(
            None, description="Preferred category; required when strict=true."
        ),
        location: Optional[str] = Query(
            None, description="Preferred city/state; required when strict=true."
        ),
        strict: bool = Query(
            False, description="Apply category/location as hard filters."
        ),
        engine: VendorSearchEngine = Depends(_get_engine),
    ) -> SearchResponse:
        return _run_search(engine, q, top_k, category, location, strict)

    @app.post("/search", response_model=SearchResponse, tags=["search"])
    def search_post(
        payload: SearchRequest,
        engine: VendorSearchEngine = Depends(_get_engine),
    ) -> SearchResponse:
        return _run_search(
            engine,
            payload.query,
            payload.top_k,
            payload.category,
            payload.location,
            payload.strict,
        )

    @app.get(
        "/vendors/{vendor_id}",
        response_model=VendorDetail,
        tags=["vendors"],
    )
    def get_vendor(
        vendor_id: str,
        engine: VendorSearchEngine = Depends(_get_engine),
    ) -> VendorDetail:
        record = engine.get_vendor(vendor_id)
        if record is None:
            raise HTTPException(
                status_code=404, detail=f"Vendor '{vendor_id}' not found."
            )
        return VendorDetail(**record)

    @app.get("/facets", response_model=FacetsResponse, tags=["vendors"])
    def facets(engine: VendorSearchEngine = Depends(_get_engine)) -> FacetsResponse:
        return FacetsResponse(**engine.facets())

    return app


def _get_engine(request: Request) -> VendorSearchEngine:
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(
            status_code=503, detail="Search index is not loaded yet."
        )
    return engine


def _run_search(
    engine: VendorSearchEngine,
    query: str,
    top_k: int,
    category: Optional[str],
    location: Optional[str],
    strict: bool,
) -> SearchResponse:
    try:
        hits, trace = engine.search_with_trace(
            query=query,
            top_k=top_k,
            category=category,
            location=location,
            strict=strict,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return SearchResponse(
        query=query.strip(),
        top_k=top_k,
        count=len(hits),
        results=[VendorHit.from_hit(hit) for hit in hits],
        trace=SearchTraceResponse(**asdict(trace)),
    )


app = create_app()
