"""Tests for synthetic data quality.

Validates the structural integrity and content quality of generated
synthetic clinical notes stored in synthetic_raw.jsonl.

Tests are skipped when the data files do not exist (e.g. in CI or
before the generation pipeline has been run).
"""

import json
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Path constants
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SYNTHETIC_RAW = _PROJECT_ROOT / "data" / "intermediate" / "synthetic_raw.jsonl"
_LABEL_SPACES_DIR = _PROJECT_ROOT / "data" / "hcc_bench_v28" / "label_spaces"
_ICD_TO_HCC_PATH = _LABEL_SPACES_DIR / "icd_to_hcc_payable.json"

_SYNTHETIC_EXISTS = _SYNTHETIC_RAW.exists()
_LABEL_SPACE_EXISTS = _ICD_TO_HCC_PATH.exists()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_synthetic_records() -> list:
    """Load all records from synthetic_raw.jsonl."""
    records = []
    with open(_SYNTHETIC_RAW, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _load_payable_icd_set() -> set:
    """Load the set of all payable ICD codes from icd_to_hcc_payable.json."""
    with open(_ICD_TO_HCC_PATH, encoding="utf-8") as f:
        mapping = json.load(f)
    return set(mapping.keys())


def _record_id(record: dict, index: int = -1) -> str:
    """Get a human-readable identifier for a record, falling back to index."""
    return record.get("id", f"<record-at-line-{index}>")


# ===================================================================
# Tests: structural validation of synthetic_raw.jsonl
# ===================================================================

@pytest.mark.skipif(
    not _SYNTHETIC_EXISTS,
    reason="synthetic_raw.jsonl not found on disk",
)
class TestSyntheticRecordStructure:
    """Verify each record has the required fields and correct types."""

    @pytest.fixture(autouse=True, scope="class")
    def _load_records(self, request):
        request.cls.records = _load_synthetic_records()

    def test_file_is_nonempty(self):
        assert len(self.records) > 0, "synthetic_raw.jsonl is empty"

    def test_all_records_have_core_fields(self):
        """Every record must have text, icd10_codes, and source at minimum."""
        required = {"text", "icd10_codes", "source"}
        for i, record in enumerate(self.records):
            missing = required - set(record.keys())
            assert not missing, (
                f"Record {i} ({_record_id(record, i)}) missing fields: {missing}"
            )

    def test_most_records_have_id(self):
        """The majority of records should have an 'id' field.

        Some generation phases (hard-negatives, negatives) may omit it,
        so we check that at least 80% have it rather than requiring 100%.
        """
        with_id = sum(1 for r in self.records if "id" in r)
        ratio = with_id / len(self.records) if self.records else 0
        assert ratio >= 0.80, (
            f"Only {with_id}/{len(self.records)} ({ratio:.1%}) records have 'id'"
        )

    def test_id_is_string_when_present(self):
        for record in self.records:
            if "id" in record:
                assert isinstance(record["id"], str), (
                    f"Record id should be str, got {type(record['id'])}"
                )

    def test_text_is_string(self):
        for i, record in enumerate(self.records):
            assert isinstance(record["text"], str), (
                f"Record {_record_id(record, i)}: text should be str"
            )

    def test_icd10_codes_is_list(self):
        for i, record in enumerate(self.records):
            assert isinstance(record["icd10_codes"], list), (
                f"Record {_record_id(record, i)}: icd10_codes should be a list"
            )

    def test_source_field_values(self):
        """Source should be one of the known synthetic source types."""
        allowed_sources = {
            "synthetic",
            "synthetic_positive",
            "synthetic_negative",
            "synthetic_multilabel",
            "synthetic_hard_negative",
        }
        for i, record in enumerate(self.records):
            assert record["source"] in allowed_sources, (
                f"Record {_record_id(record, i)}: "
                f"unexpected source '{record['source']}'"
            )


@pytest.mark.skipif(
    not _SYNTHETIC_EXISTS,
    reason="synthetic_raw.jsonl not found on disk",
)
class TestSyntheticIDUniqueness:
    """Verify no duplicate IDs exist among records that have the 'id' field."""

    def test_no_duplicate_ids(self):
        records = _load_synthetic_records()
        ids = [r["id"] for r in records if "id" in r]
        seen = set()
        duplicates = set()
        for rid in ids:
            if rid in seen:
                duplicates.add(rid)
            seen.add(rid)
        assert len(duplicates) == 0, (
            f"Found {len(duplicates)} duplicate IDs: "
            f"{list(duplicates)[:10]}"
        )


@pytest.mark.skipif(
    not _SYNTHETIC_EXISTS,
    reason="synthetic_raw.jsonl not found on disk",
)
class TestSyntheticTextQuality:
    """Verify text content meets basic quality criteria."""

    @pytest.fixture(autouse=True, scope="class")
    def _load_records(self, request):
        request.cls.records = _load_synthetic_records()

    def test_text_is_nonempty(self):
        """No record should have an empty text field."""
        for i, record in enumerate(self.records):
            assert len(record["text"].strip()) > 0, (
                f"Record {_record_id(record, i)} has empty text"
            )

    def test_text_length_within_bounds(self):
        """Text should be at least 10 chars and at most 15000 chars.

        Some hard-negative and negative examples can be very short
        (e.g. bare problem lists), so we use a lenient lower bound.
        We verify that the vast majority (>99.5%) fall within the
        expected [10, 15000] range.
        """
        min_len = 10
        max_len = 15000
        violations = []
        for i, record in enumerate(self.records):
            text_len = len(record["text"])
            if text_len < min_len:
                violations.append(
                    f"{_record_id(record, i)}: too short ({text_len} chars)"
                )
            elif text_len > max_len:
                violations.append(
                    f"{_record_id(record, i)}: too long ({text_len} chars)"
                )
        violation_rate = len(violations) / len(self.records) if self.records else 0
        assert violation_rate < 0.005, (
            f"{len(violations)}/{len(self.records)} records ({violation_rate:.2%}) "
            f"out of bounds. First 5: {violations[:5]}"
        )

    def test_text_not_just_whitespace(self):
        for i, record in enumerate(self.records):
            stripped = record["text"].strip()
            words = stripped.split()
            assert len(words) >= 3, (
                f"Record {_record_id(record, i)}: text has fewer than 3 words"
            )


# ===================================================================
# Tests: ICD code validation against payable set
# ===================================================================

@pytest.mark.skipif(
    not (_SYNTHETIC_EXISTS and _LABEL_SPACE_EXISTS),
    reason="synthetic_raw.jsonl or icd_to_hcc_payable.json not found on disk",
)
class TestSyntheticICDValidation:
    """Verify ICD codes in synthetic data exist in the payable ICD set."""

    @pytest.fixture(autouse=True, scope="class")
    def _load_data(self, request):
        request.cls.records = _load_synthetic_records()
        request.cls.payable_icds = _load_payable_icd_set()

    def test_positive_records_have_payable_icds(self):
        """For positive records with 'id', at least one ICD should be in payable set."""
        from hcc_bench_v28.utils import normalize_icd

        positive_records = [
            r for r in self.records
            if r.get("is_positive", False)
            and r.get("source", "").startswith("synthetic_positive")
            and "id" in r
        ]
        if not positive_records:
            pytest.skip("No identifiable positive synthetic records found")

        violations = []
        for record in positive_records:
            icd_codes = record.get("icd10_codes", [])
            normalized = [normalize_icd(c) for c in icd_codes]
            payable_codes = [c for c in normalized if c in self.payable_icds]
            if not payable_codes:
                violations.append(
                    f"{record['id']}: ICDs {icd_codes} not in payable set"
                )

        assert len(violations) == 0, (
            f"{len(violations)} positive records have no payable ICD codes. "
            f"First 5: {violations[:5]}"
        )

    def test_icd_codes_are_well_formed(self):
        """ICD codes should match ICD-10-CM format.

        ICD-10-CM codes start with a letter, followed by 2 alphanumeric chars,
        then optionally a dot and up to 4 alphanumeric characters.
        Examples: E11.65, T40.1X4A, S22.088A, Z21, C7A.094.

        Some LLM-generated records may contain abbreviations (e.g. "DM2",
        "CHF") instead of formal ICD codes. We verify that the vast
        majority (>98%) of ICD codes are well-formed.
        """
        # ICD-10-CM: letter + 2 alphanumeric + optional (dot + up to 4 alphanum)
        icd_pattern = re.compile(r"^[A-Za-z][A-Za-z0-9]{2}\.?[A-Za-z0-9]{0,4}$")

        total_codes = 0
        violations = 0
        for i, record in enumerate(self.records):
            for icd in record.get("icd10_codes", []):
                total_codes += 1
                if not icd_pattern.match(icd):
                    violations += 1

        if total_codes == 0:
            pytest.skip("No ICD codes found in synthetic data")

        violation_rate = violations / total_codes
        assert violation_rate < 0.02, (
            f"{violations}/{total_codes} ({violation_rate:.2%}) ICD codes are "
            f"malformed, exceeding the 2% tolerance"
        )


# ===================================================================
# Tests: generation planning logic (mocked)
# ===================================================================

class TestGenerationPlanningLogic:
    """Test the synthetic data generation planning without calling OpenAI."""

    def test_system_prompt_is_nonempty(self):
        """The SYSTEM_PROMPT constant should exist and not be empty."""
        from hcc_bench_v28.generate_synthetic_data import SYSTEM_PROMPT
        assert isinstance(SYSTEM_PROMPT, str)
        assert len(SYSTEM_PROMPT.strip()) > 50

    def test_system_prompt_contains_clinical_guidance(self):
        """The prompt should mention clinical notes and ICD codes."""
        from hcc_bench_v28.generate_synthetic_data import SYSTEM_PROMPT
        prompt_lower = SYSTEM_PROMPT.lower()
        assert "clinical" in prompt_lower
        assert "icd" in prompt_lower or "icd-10" in prompt_lower

    @patch("hcc_bench_v28.generate_synthetic_data.load_config")
    @patch("hcc_bench_v28.generate_synthetic_data.load_icd_to_hcc_payable")
    @patch("hcc_bench_v28.generate_synthetic_data.load_payable_hcc_labels")
    @patch("hcc_bench_v28.generate_synthetic_data.load_payable_icd_labels")
    @patch("hcc_bench_v28.generate_synthetic_data.load_hierarchy")
    def test_module_imports_without_api_key(
        self,
        mock_hier,
        mock_icd_labels,
        mock_hcc_labels,
        mock_icd_hcc,
        mock_config,
    ):
        """The module should be importable even without an OpenAI API key."""
        from hcc_bench_v28 import generate_synthetic_data
        assert hasattr(generate_synthetic_data, "SYSTEM_PROMPT")


# ===================================================================
# Tests: synthetic data statistical properties
# ===================================================================

@pytest.mark.skipif(
    not _SYNTHETIC_EXISTS,
    reason="synthetic_raw.jsonl not found on disk",
)
class TestSyntheticDataStats:
    """Statistical checks on the synthetic dataset."""

    @pytest.fixture(autouse=True, scope="class")
    def _load_records(self, request):
        request.cls.records = _load_synthetic_records()

    def test_has_positive_examples(self):
        """Dataset should contain positive examples."""
        positive = [r for r in self.records if r.get("is_positive", False)]
        assert len(positive) > 0, "No positive examples found"

    def test_has_multiple_hcc_coverage(self):
        """Dataset should cover multiple distinct HCC codes."""
        all_hccs = set()
        for record in self.records:
            for hcc in record.get("hcc_codes", []):
                all_hccs.add(hcc)
        assert len(all_hccs) >= 5, (
            f"Only {len(all_hccs)} distinct HCC codes in synthetic data"
        )

    def test_has_multiple_icd_coverage(self):
        """Dataset should cover multiple distinct ICD codes."""
        all_icds = set()
        for record in self.records:
            for icd in record.get("icd10_codes", []):
                all_icds.add(icd)
        assert len(all_icds) >= 5, (
            f"Only {len(all_icds)} distinct ICD codes in synthetic data"
        )

    def test_has_variety_of_note_styles(self):
        """Dataset should have at least two different note styles."""
        styles = {r.get("note_style") for r in self.records if r.get("note_style")}
        assert len(styles) >= 2, (
            f"Only {len(styles)} note style(s) found: {styles}"
        )

    def test_average_text_length_reasonable(self):
        """Mean text length should be between 50 and 5000 characters."""
        lengths = [len(r["text"]) for r in self.records]
        avg = sum(lengths) / len(lengths)
        assert 50 <= avg <= 5000, (
            f"Average text length {avg:.0f} is outside expected range [50, 5000]"
        )
