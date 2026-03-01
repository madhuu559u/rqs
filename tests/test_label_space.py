"""Tests for label-space construction and reference-data loading.

Verifies payable HCC/ICD label spaces produced by build_payable_hcc_space
and the utility loaders in hcc_bench_v28.utils.

Two categories of tests:
  1. Tests that load actual on-disk reference files (skipped when the files
     are absent, e.g. in CI environments without data).
  2. Tests that work entirely with in-memory / temporary fixtures.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from hcc_bench_v28.utils import (
    normalize_icd,
    encode_multi_hot,
    load_payable_hcc_labels,
    load_icd_to_hcc_payable,
)
from hcc_bench_v28.build_payable_hcc_space import (
    build_payable_label_spaces,
    _normalize_icd as builder_normalize_icd,
    _normalize_hcc as builder_normalize_hcc,
)

# ---------------------------------------------------------------------------
# Path constants for on-disk reference data
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_LABEL_SPACES_DIR = _PROJECT_ROOT / "data" / "hcc_bench_v28" / "label_spaces"
_HCC_LABELS_PATH = _LABEL_SPACES_DIR / "payable_hcc_labels.json"
_ICD_LABELS_PATH = _LABEL_SPACES_DIR / "payable_icd_labels.json"
_ICD_TO_HCC_PATH = _LABEL_SPACES_DIR / "icd_to_hcc_payable.json"
_REFERENCE_DIR = _PROJECT_ROOT / "data" / "reference"
_ICD_TO_HCC_CSV = _REFERENCE_DIR / "v28_icd_to_hcc.csv"

_LABEL_SPACE_FILES_EXIST = (
    _HCC_LABELS_PATH.exists()
    and _ICD_LABELS_PATH.exists()
    and _ICD_TO_HCC_PATH.exists()
)

_REFERENCE_CSV_EXISTS = _ICD_TO_HCC_CSV.exists()


# ===================================================================
# Tests requiring on-disk label-space JSONs
# ===================================================================

@pytest.mark.skipif(
    not _LABEL_SPACE_FILES_EXIST,
    reason="Label-space JSON files not found on disk",
)
class TestPayableHCCLabelsOnDisk:
    """Tests that load payable_hcc_labels.json from disk."""

    @pytest.fixture(autouse=True)
    def _load(self):
        with open(_HCC_LABELS_PATH, encoding="utf-8") as f:
            self.hcc_data = json.load(f)
        # Separate metadata from the forward mapping
        self.idx_to_hcc = self.hcc_data.get("idx_to_hcc", {})
        self.num_labels = self.hcc_data.get("num_labels", 0)
        self.hcc_to_idx = {
            k: v for k, v in self.hcc_data.items()
            if k not in ("idx_to_hcc", "num_labels")
        }

    def test_known_hccs_present(self):
        """Spot-check that well-known payment HCCs are in the label space."""
        for hcc in ("HCC1", "HCC37", "HCC224"):
            assert hcc in self.hcc_to_idx, f"{hcc} missing from payable HCC labels"

    def test_num_labels_matches_forward_map(self):
        """num_labels should equal the number of HCC -> index entries."""
        assert self.num_labels == len(self.hcc_to_idx)

    def test_indices_are_contiguous(self):
        """HCC indices should form a contiguous 0..N-1 range."""
        indices = sorted(self.hcc_to_idx.values())
        expected = list(range(len(self.hcc_to_idx)))
        assert indices == expected

    def test_idx_to_hcc_is_consistent(self):
        """idx_to_hcc and hcc_to_idx should be exact inverses."""
        for hcc, idx in self.hcc_to_idx.items():
            assert self.idx_to_hcc.get(str(idx)) == hcc, (
                f"Reverse lookup mismatch at idx={idx}: "
                f"expected {hcc}, got {self.idx_to_hcc.get(str(idx))}"
            )

    def test_no_non_payment_hccs(self):
        """All HCC keys should start with 'HCC' followed by a number."""
        for hcc in self.hcc_to_idx:
            assert hcc.startswith("HCC"), f"Unexpected key: {hcc}"
            # The part after 'HCC' should be a positive integer
            numeric_part = hcc[3:]
            assert numeric_part.isdigit(), f"Non-numeric HCC suffix: {hcc}"


@pytest.mark.skipif(
    not _LABEL_SPACE_FILES_EXIST,
    reason="Label-space JSON files not found on disk",
)
class TestICDToHCCMappingOnDisk:
    """Tests for icd_to_hcc_payable.json loaded from disk."""

    @pytest.fixture(autouse=True)
    def _load(self):
        with open(_ICD_TO_HCC_PATH, encoding="utf-8") as f:
            self.icd_to_hcc = json.load(f)
        with open(_HCC_LABELS_PATH, encoding="utf-8") as f:
            hcc_data = json.load(f)
        self.valid_hccs = {
            k for k in hcc_data if k not in ("idx_to_hcc", "num_labels")
        }

    def test_icd_to_hcc_is_nonempty(self):
        assert len(self.icd_to_hcc) > 0

    def test_e1165_maps_to_hcc(self):
        """E1165 (Type 2 DM with hyperglycemia) should map to an HCC code."""
        assert "E1165" in self.icd_to_hcc
        mapped = self.icd_to_hcc["E1165"]
        assert isinstance(mapped, list), "ICD -> HCC mapping value should be a list"
        assert len(mapped) >= 1

    def test_mapped_hccs_are_in_payable_set(self):
        """Every HCC code in the forward mapping must exist in payable_hcc_labels."""
        for icd, hccs in self.icd_to_hcc.items():
            for hcc in hccs:
                assert hcc in self.valid_hccs, (
                    f"ICD {icd} maps to {hcc}, which is not in the payable HCC set"
                )

    def test_icd_codes_are_normalized(self):
        """All ICD keys should be uppercase with no dots or spaces."""
        for icd in self.icd_to_hcc:
            assert icd == icd.upper().replace(".", "").strip(), (
                f"ICD code not normalized: '{icd}'"
            )


# ===================================================================
# Tests: multi-hot encoding round-trip
# ===================================================================

class TestMultiHotEncoding:
    """Test multi-hot encoding / decoding round-trips."""

    @pytest.fixture
    def small_label_space(self):
        """A small label space for encoding tests."""
        return {"HCC1": 0, "HCC37": 1, "HCC92": 2, "HCC224": 3}

    def test_single_label_encoding(self, small_label_space):
        vec = encode_multi_hot(["HCC37"], small_label_space)
        assert vec == [0, 1, 0, 0]

    def test_multi_label_encoding(self, small_label_space):
        vec = encode_multi_hot(["HCC1", "HCC224"], small_label_space)
        assert vec == [1, 0, 0, 1]

    def test_empty_labels_encoding(self, small_label_space):
        vec = encode_multi_hot([], small_label_space)
        assert vec == [0, 0, 0, 0]

    def test_all_labels_encoding(self, small_label_space):
        vec = encode_multi_hot(["HCC1", "HCC37", "HCC92", "HCC224"], small_label_space)
        assert vec == [1, 1, 1, 1]

    def test_encoding_roundtrip(self, small_label_space):
        """Encode then decode: active labels should match original list."""
        labels_in = ["HCC37", "HCC224"]
        vec = encode_multi_hot(labels_in, small_label_space)
        # Decode: find indices where vec == 1
        idx_to_label = {v: k for k, v in small_label_space.items()}
        labels_out = [idx_to_label[i] for i, v in enumerate(vec) if v == 1]
        assert set(labels_out) == set(labels_in)

    def test_unknown_label_is_skipped(self, small_label_space):
        """An unknown label should be silently skipped (warned, not raised)."""
        vec = encode_multi_hot(["HCC37", "UNKNOWN"], small_label_space)
        assert vec == [0, 1, 0, 0]

    def test_vector_length_matches_label_space(self, small_label_space):
        vec = encode_multi_hot(["HCC1"], small_label_space)
        assert len(vec) == len(small_label_space)


# ===================================================================
# Tests: ICD normalization
# ===================================================================

class TestNormalizeICD:
    """Test the normalize_icd utility function."""

    def test_removes_dots(self):
        assert normalize_icd("E11.65") == "E1165"

    def test_uppercases(self):
        assert normalize_icd("e11.65") == "E1165"

    def test_strips_whitespace(self):
        assert normalize_icd("  E11.65  ") == "E1165"

    def test_already_normalized(self):
        assert normalize_icd("E1165") == "E1165"

    def test_non_string_returns_empty(self):
        assert normalize_icd(123) == ""

    def test_empty_string(self):
        assert normalize_icd("") == ""

    def test_complex_code(self):
        assert normalize_icd("Z87.39") == "Z8739"


# ===================================================================
# Tests: build_payable_label_spaces from a temp CSV
# ===================================================================

class TestBuildPayableLabelSpaces:
    """Test the builder itself using a temp CSV fixture."""

    @pytest.fixture
    def icd_hcc_csv(self, tmp_path):
        """Create a minimal v28_icd_to_hcc.csv in a temp directory."""
        csv_content = (
            "icd10_code,cc_number,hcc_code,cc_label,is_payment_hcc\n"
            "E11.65,37,HCC 37,Diabetes Chronic,True\n"
            "E11.9,38,HCC 38,Diabetes No Comp,True\n"
            "E11.21,37,HCC 37,Diabetes Chronic,True\n"
            "I50.22,222,HCC 222,Heart Failure High,True\n"
            "N18.4,329,HCC 329,CKD Stage 4,True\n"
            "Z00.00,999,HCC 999,General Exam,False\n"
        )
        csv_path = tmp_path / "v28_icd_to_hcc.csv"
        csv_path.write_text(csv_content, encoding="utf-8")
        return csv_path

    def test_build_creates_three_files(self, icd_hcc_csv, tmp_path):
        output_dir = tmp_path / "output"
        stats = build_payable_label_spaces(icd_hcc_csv, output_dir)
        assert (output_dir / "payable_hcc_labels.json").exists()
        assert (output_dir / "payable_icd_labels.json").exists()
        assert (output_dir / "icd_to_hcc_payable.json").exists()

    def test_non_payment_excluded(self, icd_hcc_csv, tmp_path):
        """Non-payment HCCs (Z00.00 -> HCC 999) should be excluded."""
        output_dir = tmp_path / "output"
        build_payable_label_spaces(icd_hcc_csv, output_dir)
        with open(output_dir / "payable_hcc_labels.json", encoding="utf-8") as f:
            data = json.load(f)
        # HCC999 is not a payment HCC and should be absent
        assert "HCC999" not in data

    def test_stats_counts_correct(self, icd_hcc_csv, tmp_path):
        output_dir = tmp_path / "output"
        stats = build_payable_label_spaces(icd_hcc_csv, output_dir)
        # 4 unique payment HCCs: HCC37, HCC38, HCC222, HCC329
        assert stats["num_payment_hccs"] == 4
        # 5 unique payment ICDs: E1165, E119, E1121, I5022, N184
        assert stats["num_payment_icds"] == 5

    def test_icd_to_hcc_mapping_correct(self, icd_hcc_csv, tmp_path):
        output_dir = tmp_path / "output"
        build_payable_label_spaces(icd_hcc_csv, output_dir)
        with open(output_dir / "icd_to_hcc_payable.json", encoding="utf-8") as f:
            mapping = json.load(f)
        # E1165 should map to HCC37
        assert "E1165" in mapping
        assert "HCC37" in mapping["E1165"]
        # E1121 should also map to HCC37
        assert "E1121" in mapping
        assert "HCC37" in mapping["E1121"]

    def test_idx_to_hcc_reverse_is_correct(self, icd_hcc_csv, tmp_path):
        output_dir = tmp_path / "output"
        build_payable_label_spaces(icd_hcc_csv, output_dir)
        with open(output_dir / "payable_hcc_labels.json", encoding="utf-8") as f:
            data = json.load(f)
        idx_to_hcc = data["idx_to_hcc"]
        num_labels = data["num_labels"]
        # Forward map (exclude metadata keys)
        forward = {k: v for k, v in data.items() if k not in ("idx_to_hcc", "num_labels")}
        # Every forward entry should have a matching reverse entry
        for hcc, idx in forward.items():
            assert idx_to_hcc[str(idx)] == hcc

    def test_num_labels_matches(self, icd_hcc_csv, tmp_path):
        output_dir = tmp_path / "output"
        build_payable_label_spaces(icd_hcc_csv, output_dir)
        with open(output_dir / "payable_hcc_labels.json", encoding="utf-8") as f:
            data = json.load(f)
        forward = {k: v for k, v in data.items() if k not in ("idx_to_hcc", "num_labels")}
        assert data["num_labels"] == len(forward)


# ===================================================================
# Tests: builder normalization helpers
# ===================================================================

class TestBuilderNormalization:
    """Test the internal normalization helpers in build_payable_hcc_space."""

    def test_normalize_icd_removes_dots(self):
        assert builder_normalize_icd("E11.65") == "E1165"

    def test_normalize_hcc_removes_spaces(self):
        assert builder_normalize_hcc("HCC 37") == "HCC37"

    def test_normalize_hcc_strips(self):
        assert builder_normalize_hcc("  HCC 92  ") == "HCC92"
