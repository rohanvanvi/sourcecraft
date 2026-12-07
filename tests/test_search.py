import pytest

from msme_vendors.search import (
    VendorSearchEngine,
    category_match_score,
    location_match_score,
)


def test_semantic_ranking_returns_relevant_vendors(engine):
    hits = engine.search("CNC machining of aerospace brackets", top_k=3)

    assert len(hits) == 3
    assert hits[0].category == "CNC Machining & Precision Components"
    assert [hit.rank for hit in hits] == [1, 2, 3]
    assert hits[0].score >= hits[1].score >= hits[2].score
    assert hits[0].category_score is None
    assert hits[0].location_score is None


def test_category_preference_and_strict_filter(engine):
    preferred = engine.search(
        "packaging boxes", top_k=2, category="Industrial Packaging"
    )
    assert preferred[0].category == "Industrial Packaging"
    assert preferred[0].category_score == 1.0

    strict = engine.search(
        "packaging",
        top_k=5,
        category="Industrial Packaging",
        strict=True,
    )
    assert len(strict) == 2
    assert {hit.category for hit in strict} == {"Industrial Packaging"}


def test_location_strict_filter(engine):
    hits = engine.search("packaging", top_k=5, location="Pune", strict=True)

    assert hits
    assert all(hit.city == "Pune" for hit in hits)
    assert {hit.vendor_id for hit in hits} <= {"V-001", "V-004"}
    assert all(hit.location_score is not None for hit in hits)


def test_strict_filters_with_no_matches_returns_empty(engine):
    hits = engine.search(
        "packaging", top_k=5, location="Kerala", strict=True
    )
    assert hits == []


def test_top_k_is_respected_and_capped_by_catalogue_size(engine):
    assert len(engine.search("components", top_k=2)) == 2
    assert len(engine.search("components", top_k=100)) == 6


@pytest.mark.parametrize("query", ["", "   "])
def test_empty_query_is_rejected(engine, query):
    with pytest.raises(ValueError, match="must not be empty"):
        engine.search(query)


def test_invalid_top_k_is_rejected(engine):
    with pytest.raises(ValueError, match="top_k"):
        engine.search("packaging", top_k=0)


def test_vendor_lookup_and_facets(engine):
    vendor = engine.get_vendor("V-005")

    assert vendor is not None
    assert vendor["name"] == "Chennai Medical Moulding"
    assert "profile_text" not in vendor
    assert engine.get_vendor("missing") is None

    facets = engine.facets()
    assert "Industrial Packaging" in facets["categories"]
    assert "Pune" in facets["cities"]
    assert "Tamil Nadu" in facets["states"]


def test_category_match_scoring_variants():
    assert category_match_score("Industrial Packaging", "Industrial Packaging") == 1.0
    assert category_match_score(
        "CNC Machining & Precision Components", "CNC Machining"
    ) == 0.85
    assert category_match_score("Moulding & Plastics", "moulding") == 0.85
    assert category_match_score("Industrial Packaging", "Textiles") == 0.0
    assert category_match_score("Industrial Packaging", None) is None


def test_location_match_scoring_variants():
    assert location_match_score("Pune", "Maharashtra", "Pune") == 1.0
    assert location_match_score("Pune", "Maharashtra", "Maharashtra") == 1.0
    assert location_match_score("Pune", "Maharashtra", "Pune, Maharashtra") == 0.9
    assert location_match_score("Bengaluru", "Karnataka", "Bangalore") == 1.0
    assert location_match_score("Pune", "Maharashtra", "Kerala") == 0.0
    assert location_match_score("Pune", "Maharashtra", None) is None


def test_engine_can_auto_build_missing_artifacts(tmp_path, vendor_csv, fake_embedder):
    artifact_dir = tmp_path / "new-artifacts"

    engine = VendorSearchEngine.from_artifacts(
        artifact_dir=artifact_dir,
        data_path=vendor_csv,
        embedder=fake_embedder,
        auto_build=True,
    )

    assert engine.vendor_count == 6
    assert (artifact_dir / "faiss.index").exists()
