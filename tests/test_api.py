import pytest
from fastapi.testclient import TestClient

from msme_vendors.api import create_app


@pytest.fixture
def client(engine):
    app = create_app(engine_factory=lambda: engine)
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["vendors"] == 6
    assert payload["embedding_dim"] == 6
    assert payload["model"] == "fake-embedder"
    assert "IndexFlatIP" in payload["index_type"]


def test_get_search(client):
    response = client.get(
        "/search",
        params={"q": "flexible food packaging", "top_k": 2},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["query"] == "flexible food packaging"
    assert payload["top_k"] == 2
    assert payload["count"] == 2
    assert len(payload["results"]) == 2
    result = payload["results"][0]
    assert result["rank"] == 1
    assert result["category"] == "Industrial Packaging"
    assert result["category_score"] is None
    assert 0 <= result["score"] <= 1
    assert result["vendor_id"]


def test_post_search_with_strict_category(client):
    response = client.post(
        "/search",
        json={
            "query": "packaging boxes",
            "top_k": 5,
            "category": "Industrial Packaging",
            "strict": True,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] == 2
    assert all(
        hit["category"] == "Industrial Packaging"
        for hit in payload["results"]
    )


def test_post_search_with_location_filter(client):
    response = client.post(
        "/search",
        json={
            "query": "packaging",
            "top_k": 5,
            "location": "Pune",
            "strict": True,
        },
    )

    assert response.status_code == 200
    results = response.json()["results"]
    assert results
    assert all(hit["city"] == "Pune" for hit in results)


def test_search_validation_errors(client):
    assert client.get("/search", params={"q": "x", "top_k": 0}).status_code == 422
    assert (
        client.get("/search", params={"q": "x", "top_k": 51}).status_code == 422
    )
    assert (
        client.post("/search", json={"query": "   ", "top_k": 3}).status_code
        == 400
    )


def test_vendor_detail_and_404(client):
    response = client.get("/vendors/V-004")

    assert response.status_code == 200
    payload = response.json()
    assert payload["name"] == "Pune Flexi Packaging"
    assert payload["city"] == "Pune"
    assert "profile_text" not in payload

    assert client.get("/vendors/does-not-exist").status_code == 404


def test_facets_and_root(client):
    facets = client.get("/facets")
    assert facets.status_code == 200
    assert "Industrial Packaging" in facets.json()["categories"]

    root = client.get("/")
    assert root.status_code == 200
    assert root.headers["content-type"].startswith("text/html")
    assert "Sourcecraft" in root.text

    api_info = client.get("/api")
    assert api_info.status_code == 200
    assert api_info.json()["service"] == "MSME Vendor Matching API"
    assert "/docs" in api_info.json()["docs"]
