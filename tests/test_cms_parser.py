"""Tests for CMS file parsing via LabelSpaceBuilder._load_csv and related logic.

The LabelSpaceBuilder reads four CMS reference CSVs (crosswalk, descriptions,
coefficients, hierarchies).  These tests verify column validation, filtering
to payment HCCs, and graceful error handling for malformed/missing files.
"""

import pandas as pd
import pytest

from src.label_space.builder import LabelSpaceBuilder


# ── Helpers ───────────────────────────────────────────────────────────────────


def _write_csv(path, content: str):
    """Write CSV content to a file and return the path."""
    path.write_text(content.strip() + "\n", encoding="utf-8")
    return path


# ── Tests: Parsing ICD-to-HCC mapping ────────────────────────────────────────


class TestCMSCrosswalkParsing:
    """Test parsing of the v28_icd_to_hcc.csv crosswalk file."""

    def test_crosswalk_produces_expected_columns(self, tmp_data_dir, sample_cms_crosswalk_csv):
        """The crosswalk CSV should load with icd10_code, hcc_code, is_payment_hcc columns."""
        builder = LabelSpaceBuilder(
            reference_dir=tmp_data_dir / "reference",
            output_dir=tmp_data_dir / "output",
        )
        df = builder._load_csv("v28_icd_to_hcc.csv", {"icd10_code", "hcc_code", "is_payment_hcc"})

        assert "icd10_code" in df.columns
        assert "hcc_code" in df.columns
        assert "is_payment_hcc" in df.columns
        assert len(df) == 9  # 8 payment + 1 non-payment row

    def test_crosswalk_strips_whitespace(self, tmp_data_dir):
        """Whitespace in column values should be stripped during loading."""
        csv = (
            "icd10_code,hcc_code,is_payment_hcc\n"
            "  E11.65 , HCC 37 , True \n"
        )
        _write_csv(tmp_data_dir / "reference" / "v28_icd_to_hcc.csv", csv)

        builder = LabelSpaceBuilder(
            reference_dir=tmp_data_dir / "reference",
            output_dir=tmp_data_dir / "output",
        )
        df = builder._load_csv("v28_icd_to_hcc.csv", {"icd10_code", "hcc_code", "is_payment_hcc"})

        assert df.iloc[0]["icd10_code"] == "E11.65"
        assert df.iloc[0]["hcc_code"] == "HCC 37"

    def test_crosswalk_normalises_column_names(self, tmp_data_dir):
        """Column names with mixed case or leading/trailing spaces should be normalised."""
        csv = (
            " ICD10_Code , HCC_Code , Is_Payment_HCC \n"
            "E11.65,HCC 37,True\n"
        )
        _write_csv(tmp_data_dir / "reference" / "v28_icd_to_hcc.csv", csv)

        builder = LabelSpaceBuilder(
            reference_dir=tmp_data_dir / "reference",
            output_dir=tmp_data_dir / "output",
        )
        df = builder._load_csv("v28_icd_to_hcc.csv", {"icd10_code", "hcc_code", "is_payment_hcc"})

        assert "icd10_code" in df.columns
        assert "hcc_code" in df.columns


class TestPaymentHCCFiltering:
    """Test filtering crosswalk to payment HCCs only."""

    def test_filter_to_payment_hccs(self, tmp_data_dir, sample_cms_crosswalk_csv):
        """Only rows with is_payment_hcc == True should survive the payment filter."""
        builder = LabelSpaceBuilder(
            reference_dir=tmp_data_dir / "reference",
            output_dir=tmp_data_dir / "output",
        )
        df = builder._load_csv("v28_icd_to_hcc.csv", {"icd10_code", "hcc_code", "is_payment_hcc"})
        payment_df = df[df["is_payment_hcc"] == "True"]

        # 8 payment rows, 1 non-payment (Z00.00)
        assert len(payment_df) == 8
        assert "Z00.00" not in payment_df["icd10_code"].values

    def test_non_payment_hcc_excluded(self, tmp_data_dir, sample_cms_crosswalk_csv):
        """Non-payment HCCs (like Z00.00 -> HCC 999) must be excluded."""
        builder = LabelSpaceBuilder(
            reference_dir=tmp_data_dir / "reference",
            output_dir=tmp_data_dir / "output",
        )
        df = builder._load_csv("v28_icd_to_hcc.csv", {"icd10_code", "hcc_code", "is_payment_hcc"})
        payment_df = df[df["is_payment_hcc"] == "True"]

        assert "HCC 999" not in payment_df["hcc_code"].values


# ── Tests: Parsing coefficients file ──────────────────────────────────────────


class TestCoefficientsParsing:
    """Test parsing of v28_coefficients.csv."""

    def test_coefficients_loaded_with_required_columns(
        self, tmp_data_dir, sample_coefficients_csv
    ):
        """Coefficients CSV must contain hcc_code and coefficient columns."""
        builder = LabelSpaceBuilder(
            reference_dir=tmp_data_dir / "reference",
            output_dir=tmp_data_dir / "output",
        )
        df = builder._load_csv(
            "v28_coefficients.csv",
            {"hcc_code", "coefficient_community_nondual_aged"},
        )

        assert "hcc_code" in df.columns
        assert "coefficient_community_nondual_aged" in df.columns
        assert len(df) == 6

    def test_coefficient_values_parseable_as_float(
        self, tmp_data_dir, sample_coefficients_csv
    ):
        """Each coefficient value should be parseable as a float."""
        builder = LabelSpaceBuilder(
            reference_dir=tmp_data_dir / "reference",
            output_dir=tmp_data_dir / "output",
        )
        df = builder._load_csv(
            "v28_coefficients.csv",
            {"hcc_code", "coefficient_community_nondual_aged"},
        )
        for _, row in df.iterrows():
            coeff = float(row["coefficient_community_nondual_aged"])
            assert isinstance(coeff, float)
            assert coeff > 0.0


# ── Tests: Parsing hierarchies file ──────────────────────────────────────────


class TestHierarchiesParsing:
    """Test parsing of v28_hierarchies.csv."""

    def test_hierarchies_loaded_with_required_columns(
        self, tmp_data_dir, sample_hierarchies_csv
    ):
        """Hierarchies CSV must contain parent_hcc and child_hcc columns."""
        builder = LabelSpaceBuilder(
            reference_dir=tmp_data_dir / "reference",
            output_dir=tmp_data_dir / "output",
        )
        df = builder._load_csv(
            "v28_hierarchies.csv",
            {"hcc_code", "parent_hcc", "child_hcc"},
        )

        assert "parent_hcc" in df.columns
        assert "child_hcc" in df.columns
        assert len(df) == 2

    def test_hierarchy_pairs_correct(self, tmp_data_dir, sample_hierarchies_csv):
        """Parsed hierarchy pairs should match the fixture data."""
        builder = LabelSpaceBuilder(
            reference_dir=tmp_data_dir / "reference",
            output_dir=tmp_data_dir / "output",
        )
        df = builder._load_csv(
            "v28_hierarchies.csv",
            {"hcc_code", "parent_hcc", "child_hcc"},
        )

        pairs = list(zip(df["parent_hcc"], df["child_hcc"]))
        assert ("HCC 37", "HCC 38") in pairs
        assert ("HCC 222", "HCC 225") in pairs


# ── Tests: Parsing interactions file ──────────────────────────────────────────


class TestInteractionsParsing:
    """Test parsing of interaction terms (when available)."""

    def test_interactions_csv_loadable(self, tmp_data_dir):
        """An interactions CSV with correct columns should load without error."""
        csv = (
            "hcc_pair,interaction_coefficient\n"
            "HCC_37_HCC_222,0.05\n"
            "HCC_280_HCC_329,0.03\n"
        )
        _write_csv(tmp_data_dir / "reference" / "v28_interactions.csv", csv)

        builder = LabelSpaceBuilder(
            reference_dir=tmp_data_dir / "reference",
            output_dir=tmp_data_dir / "output",
        )
        df = builder._load_csv(
            "v28_interactions.csv",
            {"hcc_pair", "interaction_coefficient"},
        )

        assert len(df) == 2
        assert "hcc_pair" in df.columns


# ── Tests: Malformed / missing file handling ─────────────────────────────────


class TestMalformedFileHandling:
    """Test that the builder raises clear errors for bad inputs."""

    def test_missing_file_raises_file_not_found(self, tmp_data_dir):
        """A missing CSV should raise FileNotFoundError."""
        builder = LabelSpaceBuilder(
            reference_dir=tmp_data_dir / "reference",
            output_dir=tmp_data_dir / "output",
        )
        with pytest.raises(FileNotFoundError, match="Required reference file not found"):
            builder._load_csv("nonexistent.csv", {"icd10_code"})

    def test_missing_columns_raises_value_error(self, tmp_data_dir):
        """A CSV missing required columns should raise ValueError."""
        csv = "icd10_code,description\nE11.65,Diabetes\n"
        _write_csv(tmp_data_dir / "reference" / "bad_crosswalk.csv", csv)

        builder = LabelSpaceBuilder(
            reference_dir=tmp_data_dir / "reference",
            output_dir=tmp_data_dir / "output",
        )
        with pytest.raises(ValueError, match="missing required columns"):
            builder._load_csv("bad_crosswalk.csv", {"icd10_code", "hcc_code", "is_payment_hcc"})

    def test_nonexistent_reference_dir_raises_error(self, tmp_path):
        """Initialising with a non-existent reference dir should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="Reference directory does not exist"):
            LabelSpaceBuilder(
                reference_dir=tmp_path / "does_not_exist",
                output_dir=tmp_path / "output",
            )

    def test_empty_csv_loads_with_zero_rows(self, tmp_data_dir):
        """An empty CSV (header only) should load as a zero-row DataFrame."""
        csv = "icd10_code,hcc_code,is_payment_hcc\n"
        _write_csv(tmp_data_dir / "reference" / "empty.csv", csv)

        builder = LabelSpaceBuilder(
            reference_dir=tmp_data_dir / "reference",
            output_dir=tmp_data_dir / "output",
        )
        df = builder._load_csv("empty.csv", {"icd10_code", "hcc_code", "is_payment_hcc"})

        assert len(df) == 0
        assert "icd10_code" in df.columns
