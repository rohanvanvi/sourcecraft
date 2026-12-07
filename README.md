# sourcecraft

Semantic search engine and web workspace for discovering Indian MSME suppliers by capability, category, and location.

Built with Python, `sentence-transformers` (`all-MiniLM-L6-v2`), FAISS (`IndexFlatIP`), FastAPI, and a dependency-free HTML/CSS/JS frontend.

> Note: `data/vendors.csv` is a synthetic 40-vendor sample dataset (10 categories, 18 cities, 10 states) created for local development and testing.

## How it works

1. Vendor records (`name`, `category`, `city`, `state`, `description`, `capabilities`, `certifications`) are loaded with Pandas, validated, and formatted into profile text.
2. `all-MiniLM-L6-v2` encodes each profile into a 384-dimensional L2-normalised vector.
3. FAISS `IndexFlatIP` stores the vectors on disk (`artifacts/`) so subsequent runs skip re-embedding unless `data/vendors.csv`, the model, or the pipeline version changes.
4. Queries are embedded at search time, matched in FAISS, and re-ranked by blending semantic similarity (`0.70`), category match (`0.20`), and location match (`0.10`), with an optional `strict` filter mode.

## Setup & Local Run

Requires Python 3.9+.

```bash
git clone https://github.com/rohanvanvi/sourcecraft.git
cd sourcecraft

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Build embeddings and FAISS index (~90 MB model download on first run)
python -m msme_vendors.cli build

# Start the web UI + API
python -m msme_vendors.cli serve
```

- Web UI: http://127.0.0.1:8000/
- OpenAPI docs: http://127.0.0.1:8000/docs

## CLI

```bash
python -m msme_vendors.cli build
python -m msme_vendors.cli info
python -m msme_vendors.cli search "CNC machining of aerospace brackets" -k 3
python -m msme_vendors.cli search "export cartons" --category Packaging --location Gujarat --strict -k 5
python -m msme_vendors.cli search "EV battery enclosure" -k 2 --json
python -m msme_vendors.cli serve --host 127.0.0.1 --port 8000
```

City aliases (e.g. `Bangalore` -> `Bengaluru`, `Bombay` -> `Mumbai`, `Gurgaon` -> `Gurugram`) and common spelling variants (`moulding` / `molding`, `anodising` / `anodizing`, `fibre` / `fiber`, `colour` / `color`) are normalised automatically.

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Sourcecraft web UI |
| `GET` | `/api` | Service metadata and endpoint list |
| `GET` | `/health` | Index status, model name, vendor count, vector dimension |
| `GET` | `/search` | Query params: `q`, `top_k` (1-50), `category`, `location`, `strict` |
| `POST` | `/search` | JSON body equivalent of `GET /search` |
| `GET` | `/vendors/{vendor_id}` | Single vendor record |
| `GET` | `/facets` | Available categories, cities, and states |
| `GET` | `/docs` | Swagger UI |

Example request:

```bash
curl -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "EV battery pack enclosure",
    "top_k": 3,
    "location": "Gujarat",
    "strict": true
  }'
```

## Project Structure

```text
.
├── data/
│   └── vendors.csv              # 40-vendor sample catalogue
├── msme_vendors/
│   ├── config.py                # Paths, model config, ranking weights, limits
│   ├── data.py                  # CSV loading, validation, profile_text builder
│   ├── embedder.py              # Lazy SentenceTransformer wrapper
│   ├── index_store.py           # FAISS artifact persistence and staleness checks
│   ├── search.py                # FAISS retrieval, hybrid scoring, query trace
│   ├── api.py                   # FastAPI service, static UI mount, warm-up
│   ├── cli.py                   # CLI commands (build, search, info, serve)
│   └── web/                     # Static frontend (HTML, CSS, JS, fonts, icons)
├── tests/                       # Unit and API tests (offline fake embedder)
├── Dockerfile                   # Container build (CPU PyTorch + pre-built index)
├── render.yaml                  # Render blueprint config
├── requirements.txt
└── requirements-dev.txt
```

## Configuration

| Environment Variable | Default |
| --- | --- |
| `MSME_DATA_PATH` | `data/vendors.csv` |
| `MSME_ARTIFACT_DIR` | `artifacts/` |
| `MSME_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` |

## Tests

The test suite uses a deterministic fake embedder so it runs offline without downloading MiniLM:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Deployment (Render / Docker)

A `Dockerfile` and `render.yaml` are included for container deployment. The image installs CPU-only PyTorch and runs `python -m msme_vendors.cli build` during build time so `all-MiniLM-L6-v2` and the FAISS index are baked in.

If deploying to Render, connect this repository as a Blueprint (`render.yaml`) or Docker Web Service with `/health` as the health check path. Note that loading PyTorch and MiniLM can exceed 512 MB RAM, so use a 2 GB RAM plan (`standard`) if you hit out-of-memory errors on the free tier.

## Author

Developed by **[Rohan Vanvi](https://rohanvanvi.vercel.app)** · [GitHub](https://github.com/rohanvanvi/sourcecraft).
