"""Command-line interface for building, searching and serving the index."""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

from .config import ARTIFACT_DIR, DATA_PATH, DEFAULT_TOP_K, MODEL_NAME
from .index_store import (
    build_index,
    get_index_status,
)
from .search import SearchHit, VendorSearchEngine


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    handler = {
        "build": _cmd_build,
        "search": _cmd_search,
        "info": _cmd_info,
        "serve": _cmd_serve,
    }[args.command]

    try:
        return handler(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="msme-vendors",
        description=(
            "Semantic MSME vendor matching with all-MiniLM-L6-v2, FAISS "
            "and hybrid category/location ranking."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser(
        "build", help="Embed the vendor data and write FAISS artifacts."
    )
    _add_artifacts_option(build)

    search = subparsers.add_parser(
        "search", help="Search vendors with a natural-language query."
    )
    search.add_argument(
        "query",
        nargs="+",
        help="Natural-language description of the vendor or capability needed.",
    )
    search.add_argument(
        "-k",
        "--top-k",
        type=_positive_int,
        default=DEFAULT_TOP_K,
        help=f"Number of results to return (default: {DEFAULT_TOP_K}).",
    )
    search.add_argument(
        "--category",
        default=None,
        help="Prefer a category; exact/partial names both work.",
    )
    search.add_argument(
        "--location",
        default=None,
        help="Prefer a city or state.",
    )
    search.add_argument(
        "--strict",
        action="store_true",
        help="Treat category/location as hard filters.",
    )
    search.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON."
    )
    _add_artifacts_option(search)

    serve = subparsers.add_parser("serve", help="Start the FastAPI service.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument(
        "--reload", action="store_true", help="Reload on source changes (development)."
    )
    _add_artifacts_option(serve)

    info = subparsers.add_parser(
        "info", help="Show index status without loading the embedding model."
    )
    _add_artifacts_option(info)

    return parser


def _add_artifacts_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=None,
        help=f"Directory for embeddings/index artifacts (default: {ARTIFACT_DIR}).",
    )


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _cmd_build(args: argparse.Namespace) -> int:
    artifact_dir = args.artifacts or ARTIFACT_DIR
    build_index(
        artifact_dir=artifact_dir,
        data_path=DATA_PATH,
        progress=lambda message: print(message, flush=True),
    )
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    artifact_dir = args.artifacts or ARTIFACT_DIR
    query = " ".join(args.query).strip()

    engine = VendorSearchEngine.from_artifacts(
        artifact_dir=artifact_dir,
        auto_build=True,
        progress=lambda message: print(message, file=sys.stderr, flush=True),
    )
    hits = engine.search(
        query=query,
        top_k=args.top_k,
        category=args.category,
        location=args.location,
        strict=args.strict,
    )

    if args.json:
        payload = {
            "query": query,
            "count": len(hits),
            "results": [asdict(hit) for hit in hits],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        _print_hits(query, hits, args.top_k)
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    artifact_dir = args.artifacts or ARTIFACT_DIR
    status = get_index_status(artifact_dir, DATA_PATH, MODEL_NAME)

    print(f"Artifacts : {artifact_dir}")
    print(f"Data      : {DATA_PATH}")
    if not status.ready:
        print(f"Status    : {status.reason}")
        return 1

    manifest = status.manifest or {}
    print(f"Status    : ready — {manifest.get('num_vendors', '?')} vendors, "
          f"{manifest.get('num_categories', '?')} categories")
    print(f"Model     : {manifest.get('model_name', '?')}")
    print(f"Vectors   : {manifest.get('embedding_dim', '?')} dimensions, "
          f"{manifest.get('index_type', '?')}")
    print(f"Created   : {manifest.get('created_at', '?')}")
    size_kb = sum(
        path.stat().st_size for path in artifact_dir.iterdir() if path.is_file()
    ) / 1024
    print(f"Size      : {size_kb:.1f} KB")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    if args.artifacts:
        os.environ["MSME_ARTIFACT_DIR"] = str(args.artifacts)
    try:
        import uvicorn
    except ImportError as exc:
        raise RuntimeError(
            "uvicorn is not installed. Run `python -m pip install -r requirements.txt`."
        ) from exc

    uvicorn.run(
        "msme_vendors.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def _print_hits(query: str, hits: List[SearchHit], top_k: int) -> None:
    print(f'Query: "{query}"')
    if not hits:
        print(f"No matching vendors found (top_k={top_k}).")
        return

    print(f"Top {len(hits)} of {top_k} requested result(s):\n")
    for hit in hits:
        print(f"{hit.rank}. {hit.name}  —  score {hit.score:.3f}")
        meta = f"   {hit.category}  ·  {hit.city}, {hit.state}"
        if hit.certifications:
            meta += f"  ·  {hit.certifications}"
        print(meta)
        for line in textwrap.wrap(hit.description, width=96):
            print(f"   {line}")

        breakdown = [f"semantic {hit.semantic_score:.3f}"]
        if hit.category_score is not None:
            breakdown.append(f"category {hit.category_score:.3f}")
        if hit.location_score is not None:
            breakdown.append(f"location {hit.location_score:.3f}")
        print(f"   {' | '.join(breakdown)}\n")


if __name__ == "__main__":
    raise SystemExit(main())
