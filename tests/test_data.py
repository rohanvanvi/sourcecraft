import pandas as pd
import pytest

from msme_vendors.data import load_vendors


def test_load_vendors_builds_embedding_profile(vendor_csv):
    df = load_vendors(vendor_csv)

    assert len(df) == 6
    assert "profile_text" in df.columns
    first = df.iloc[0]
    assert first["name"] in first["profile_text"]
    assert first["city"] in first["profile_text"]
    assert first["description"] in first["profile_text"]
    assert first["certifications"] in first["profile_text"]


def test_missing_required_column_is_rejected(vendor_csv):
    df = pd.read_csv(vendor_csv).drop(columns=["description"])
    df.to_csv(vendor_csv, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_vendors(vendor_csv)


def test_blank_description_is_rejected(vendor_csv):
    df = pd.read_csv(vendor_csv)
    df.loc[0, "description"] = "   "
    df.to_csv(vendor_csv, index=False)

    with pytest.raises(ValueError, match="blank value"):
        load_vendors(vendor_csv)


def test_duplicate_vendor_ids_are_rejected(vendor_csv):
    df = pd.read_csv(vendor_csv)
    duplicated = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    duplicated.to_csv(vendor_csv, index=False)

    with pytest.raises(ValueError, match="Duplicate vendor_id"):
        load_vendors(vendor_csv)


def test_missing_file_has_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Vendor data not found"):
        load_vendors(tmp_path / "does-not-exist.csv")
