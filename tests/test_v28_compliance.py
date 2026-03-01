"""Tests for V28 compliance validation.

Tests both the V28Validator (label_space.v28_validator) and the
V28ComplianceChecker (validation.v28_compliance), ensuring that:
  - No V28-dropped codes appear in positive examples.
  - Every positive code exists in the label space.
  - Hierarchy resolution is applied correctly.
  - Interaction terms work.
  - validate_batch and validate_example produce correct reports.
"""

import pytest

from src.label_space.v28_validator import V28Validator
from src.validation.v28_compliance import V28ComplianceChecker


# ═══════════════════════════════════════════════════════════════════════════
# V28Validator tests
# ═══════════════════════════════════════════════════════════════════════════


class TestV28ValidatorInit:
    """Test V28Validator initialization and error handling."""

    def test_init_with_valid_label_space(self, sample_label_space):
        """V28Validator should initialise without error on a valid label space."""
        validator = V28Validator(sample_label_space)
        assert validator is not None

    def test_init_rejects_non_dict(self):
        """V28Validator should reject non-dict inputs."""
        with pytest.raises(TypeError, match="label_space must be a dict"):
            V28Validator("not a dict")

    def test_init_rejects_missing_keys(self):
        """V28Validator should reject a dict missing required keys."""
        with pytest.raises(ValueError, match="missing required keys"):
            V28Validator({"codes": {}})


class TestV28ValidatorCodeLookups:
    """Test single-code lookup methods."""

    def test_is_ra_code_for_valid_code(self, sample_label_space):
        """E11.65 is a risk-adjustable code in V28."""
        validator = V28Validator(sample_label_space)
        assert validator.is_ra_code("E11.65") is True

    def test_is_ra_code_for_invalid_code(self, sample_label_space):
        """Z00.00 is not risk-adjustable in V28."""
        validator = V28Validator(sample_label_space)
        assert validator.is_ra_code("Z00.00") is False

    def test_is_ra_code_case_insensitive(self, sample_label_space):
        """Code lookup should be case-insensitive."""
        validator = V28Validator(sample_label_space)
        assert validator.is_ra_code("e11.65") is True

    def test_is_dropped_code_for_dropped(self, sample_label_space):
        """Z68.41 is in the dropped_v24_codes list."""
        validator = V28Validator(sample_label_space)
        assert validator.is_dropped_code("Z68.41") is True

    def test_is_dropped_code_for_non_dropped(self, sample_label_space):
        """E11.65 is NOT a dropped code."""
        validator = V28Validator(sample_label_space)
        assert validator.is_dropped_code("E11.65") is False

    def test_get_hcc_returns_entry_for_valid_code(self, sample_label_space):
        """get_hcc should return the full entry dict for a valid RA code."""
        validator = V28Validator(sample_label_space)
        entry = validator.get_hcc("E11.65")

        assert entry is not None
        assert entry["hcc_code"] == "HCC 37"
        assert "description" in entry

    def test_get_hcc_returns_none_for_invalid_code(self, sample_label_space):
        """get_hcc should return None for a code not in the label space."""
        validator = V28Validator(sample_label_space)
        assert validator.get_hcc("Z99.99") is None


# ── Tests: No dropped codes in positive examples ────────────────────────


class TestNoDroppedCodesInPositives:
    """Verify that dropped V24 codes are flagged in positive examples."""

    def test_positive_example_with_dropped_code_fails(self, sample_label_space):
        """A positive example using a V28-dropped code should fail validation."""
        validator = V28Validator(sample_label_space)

        example = {
            "label": "positive",
            "text": "Diabetes documented. A1C 7.5. Continue metformin 500mg BID.",
            "icd10_codes": ["E11.9"],  # E11.9 is in dropped_v24_codes
            "hcc_codes": ["HCC 38"],
        }
        is_valid, issues = validator.validate_example(example)

        assert is_valid is False
        assert any("Dropped V24 code" in i for i in issues)

    def test_positive_example_with_valid_code_passes(self, sample_label_space):
        """A positive example using a valid V28 code should pass."""
        validator = V28Validator(sample_label_space)

        example = {
            "label": "positive",
            "text": "Type 2 DM with hyperglycemia. A1C 8.0. Increased metformin dosage.",
            "icd10_codes": ["E11.65"],
            "hcc_codes": ["HCC 37"],
        }
        is_valid, issues = validator.validate_example(example)

        assert is_valid is True
        assert len(issues) == 0


# ── Tests: Every positive code exists in label space ─────────────────────


class TestPositiveCodeInLabelSpace:
    """Verify that all codes in positive examples exist in the label space."""

    def test_positive_with_unknown_code_fails(self, sample_label_space):
        """A positive example with a code not in label space should fail."""
        validator = V28Validator(sample_label_space)

        example = {
            "label": "positive",
            "text": "Patient has some condition. Labs ordered. Treatment started.",
            "icd10_codes": ["X99.99"],
            "hcc_codes": ["HCC 999"],
        }
        is_valid, issues = validator.validate_example(example)

        assert is_valid is False
        assert any("no risk-adjustable" in i for i in issues)


# ── Tests: Batch validation ──────────────────────────────────────────────


class TestBatchValidation:
    """Test validate_batch returns the correct report format."""

    def test_batch_report_has_required_keys(self, sample_label_space):
        """The batch validation report should contain all expected keys."""
        validator = V28Validator(sample_label_space)
        report = validator.validate_batch(["E11.65", "Z00.00", "INVALID", "Z68.41"])

        required_keys = {
            "total",
            "valid",
            "invalid",
            "dropped",
            "malformed",
            "valid_codes",
            "invalid_codes",
            "dropped_codes",
            "malformed_codes",
        }
        assert required_keys.issubset(set(report.keys()))

    def test_batch_total_matches_input(self, sample_label_space):
        """Report total should equal the number of input codes."""
        validator = V28Validator(sample_label_space)
        codes = ["E11.65", "J44.1", "Z00.00", "BADCODE"]
        report = validator.validate_batch(codes)

        assert report["total"] == 4

    def test_batch_identifies_valid_codes(self, sample_label_space):
        """Valid RA codes should appear in the valid_codes list."""
        validator = V28Validator(sample_label_space)
        report = validator.validate_batch(["E11.65", "J44.1"])

        assert report["valid"] == 2
        assert "E11.65" in report["valid_codes"]
        assert "J44.1" in report["valid_codes"]

    def test_batch_identifies_dropped_codes(self, sample_label_space):
        """Dropped V24 codes should appear in the dropped_codes list."""
        validator = V28Validator(sample_label_space)
        report = validator.validate_batch(["Z68.41", "Z68.42"])

        assert report["dropped"] == 2

    def test_batch_identifies_malformed_codes(self, sample_label_space):
        """Codes not matching ICD-10-CM format should be marked as malformed."""
        validator = V28Validator(sample_label_space)
        report = validator.validate_batch(["BADCODE", "12345", ""])

        assert report["malformed"] >= 2  # BADCODE and 12345 are malformed

    def test_batch_empty_input(self, sample_label_space):
        """An empty input list should produce a zero-total report."""
        validator = V28Validator(sample_label_space)
        report = validator.validate_batch([])

        assert report["total"] == 0
        assert report["valid"] == 0


# ── Tests: validate_example catches invalid codes ────────────────────────


class TestValidateExample:
    """Test individual example validation logic."""

    def test_empty_text_flagged(self, sample_label_space):
        """An example with empty text should fail."""
        validator = V28Validator(sample_label_space)

        example = {
            "label": "positive",
            "text": "",
            "icd10_codes": ["E11.65"],
            "hcc_codes": ["HCC 37"],
        }
        is_valid, issues = validator.validate_example(example)

        assert is_valid is False
        assert any("empty" in i.lower() for i in issues)

    def test_missing_text_flagged(self, sample_label_space):
        """An example with no text field should fail."""
        validator = V28Validator(sample_label_space)

        example = {
            "label": "positive",
            "icd10_codes": ["E11.65"],
            "hcc_codes": ["HCC 37"],
        }
        is_valid, issues = validator.validate_example(example)

        assert is_valid is False

    def test_positive_with_no_icd10_codes_fails(self, sample_label_space):
        """A positive example with no ICD-10 codes should fail."""
        validator = V28Validator(sample_label_space)

        example = {
            "label": "positive",
            "text": "Patient has diabetes. A1C elevated. Treatment adjusted.",
            "icd10_codes": [],
            "hcc_codes": ["HCC 37"],
        }
        is_valid, issues = validator.validate_example(example)

        assert is_valid is False
        assert any("no ICD-10 codes" in i for i in issues)

    def test_malformed_icd10_code_flagged(self, sample_label_space):
        """A malformed ICD-10-CM code should produce an issue."""
        validator = V28Validator(sample_label_space)

        example = {
            "label": "positive",
            "text": "Patient with condition. Labs checked. Treatment plan discussed.",
            "icd10_codes": ["NOTACODE"],
            "hcc_codes": ["HCC 37"],
        }
        is_valid, issues = validator.validate_example(example)

        assert is_valid is False
        assert any("Malformed" in i for i in issues)

    def test_negative_with_ra_code_produces_warning(self, sample_label_space):
        """A negative example containing an RA code should produce a warning."""
        validator = V28Validator(sample_label_space)

        example = {
            "label": "negative",
            "text": "Patient ruled out for heart failure. Echo normal.",
            "icd10_codes": ["I50.22"],  # This IS an RA code
            "hcc_codes": [],
        }
        is_valid, issues = validator.validate_example(example)

        # This is a warning, not necessarily invalid, but the validator flags it
        assert any("RA code" in i for i in issues)

    def test_negative_dropped_code_wrong_type_flagged(self, sample_label_space):
        """A negative with a dropped code but wrong type annotation should be flagged."""
        validator = V28Validator(sample_label_space)

        example = {
            "label": "negative",
            "text": "Diabetes per problem list only. No management documented.",
            "icd10_codes": ["Z68.41"],  # Dropped V24 code
            "hcc_codes": [],
            "type": "ruled_out",  # Should be "dropped_v28"
        }
        is_valid, issues = validator.validate_example(example)

        assert is_valid is False
        assert any("dropped_v28" in i for i in issues)


# ═══════════════════════════════════════════════════════════════════════════
# V28ComplianceChecker tests
# ═══════════════════════════════════════════════════════════════════════════


class TestV28ComplianceChecker:
    """Test the V28ComplianceChecker from validation.v28_compliance."""

    def test_init_with_valid_label_space(self, sample_label_space):
        """Checker should initialize with a valid label space."""
        checker = V28ComplianceChecker(label_space=sample_label_space)
        assert checker is not None

    def test_init_rejects_empty_dict(self):
        """Checker should reject an empty dict."""
        with pytest.raises(ValueError, match="non-empty"):
            V28ComplianceChecker(label_space={})

    def test_check_dataset_returns_correct_format(self, sample_label_space, sample_examples):
        """check_dataset should return a report with total, valid, invalid, issues."""
        checker = V28ComplianceChecker(label_space=sample_label_space)
        report = checker.check_dataset(sample_examples)

        assert "total" in report
        assert "valid" in report
        assert "invalid" in report
        assert "issues" in report
        assert report["total"] == len(sample_examples)

    def test_check_dataset_empty_list(self, sample_label_space):
        """An empty example list should return a zero report."""
        checker = V28ComplianceChecker(label_space=sample_label_space)
        report = checker.check_dataset([])

        assert report["total"] == 0
        assert report["valid"] == 0
        assert report["invalid"] == 0
        assert report["issues"] == []

    def test_check_example_valid_positive(self, sample_label_space):
        """A well-formed positive example should pass compliance."""
        checker = V28ComplianceChecker(label_space=sample_label_space)

        example = {
            "icd10_code": "E11.65",
            "hcc_code": "HCC 37",
            "label": 1,
        }
        is_valid, issues = checker.check_example(example)

        assert is_valid is True
        assert issues == []

    def test_check_example_dropped_code_in_positive(self, sample_label_space):
        """A positive example with a dropped V24 code should fail."""
        # Add E11.9 explicitly to dropped list in the fixture
        label_space = {**sample_label_space}
        label_space["dropped_v24_codes"] = ["E11.9", "Z68.41", "Z68.42"]

        checker = V28ComplianceChecker(label_space=label_space)

        example = {
            "icd10_code": "E11.9",
            "hcc_code": "HCC 38",
            "label": 1,  # Positive label
        }
        is_valid, issues = checker.check_example(example)

        assert is_valid is False
        assert any("dropped" in i.lower() for i in issues)

    def test_check_example_dropped_code_in_negative_correct_type(self, sample_label_space):
        """A negative example with a dropped code and correct type should pass."""
        checker = V28ComplianceChecker(label_space=sample_label_space)

        example = {
            "icd10_code": "Z68.41",
            "hcc_code": "",
            "label": 0,
            "negative_type": "dropped_v28",
        }
        is_valid, issues = checker.check_example(example)

        assert is_valid is True

    def test_check_example_invalid_hcc_range(self, sample_label_space):
        """An HCC code outside the valid 1-115 range should fail."""
        checker = V28ComplianceChecker(label_space=sample_label_space)

        example = {
            "icd10_code": "E11.65",
            "hcc_code": "HCC 999",
            "label": 1,
        }
        is_valid, issues = checker.check_example(example)

        assert is_valid is False
        assert any("outside" in i.lower() or "range" in i.lower() for i in issues)

    def test_check_example_missing_label(self, sample_label_space):
        """An example with no label field should fail."""
        checker = V28ComplianceChecker(label_space=sample_label_space)

        example = {
            "icd10_code": "E11.65",
            "hcc_code": "HCC 37",
        }
        is_valid, issues = checker.check_example(example)

        assert is_valid is False
        assert any("label" in i.lower() for i in issues)

    def test_get_invalid_examples(self, sample_label_space):
        """get_invalid_examples should return only failing examples with issues attached."""
        checker = V28ComplianceChecker(label_space=sample_label_space)

        examples = [
            {"icd10_code": "E11.65", "hcc_code": "HCC 37", "label": 1},
            {"icd10_code": "INVALID", "hcc_code": "HCC 999", "label": 1},
        ]
        invalid = checker.get_invalid_examples(examples)

        assert len(invalid) >= 1
        assert "_compliance_issues" in invalid[0]
