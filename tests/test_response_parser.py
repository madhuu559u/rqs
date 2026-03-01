"""Tests for LLM response parsing via ResponseParser.

The ResponseParser extracts JSON arrays from OpenAI chat completion responses,
validates each example against quality and schema rules, and enriches valid
examples with HCC metadata.

Tests cover:
  - Valid JSON extraction
  - Markdown code fence handling
  - Empty/short/long text rejection
  - Invalid MEAT label rejection
  - Enrichment with HCC data
  - Malformed JSON graceful handling
  - Unique ID generation
"""

import json
import re

import pytest

from src.synthetic.response_parser import ResponseParser


# ── Fixtures ──────────────────────────────────────────────────────────────


@pytest.fixture
def parser(sample_label_space):
    """Create a ResponseParser with the sample label space."""
    return ResponseParser(label_space=sample_label_space)


@pytest.fixture
def valid_positive_json():
    """A valid JSON response for positive examples."""
    examples = [
        {
            "text": "Patient with type 2 diabetes, A1C 8.5%. Increased metformin to 1000mg BID. Follow up in 3 months.",
            "meat_elements": ["E", "T"],
            "note_style": "assessment",
            "has_comorbidities": False,
        },
        {
            "text": "DM2 with hyperglycemia. Blood glucose trending upward. Started insulin glargine 10 units nightly. Dietary counseling provided.",
            "meat_elements": ["M", "E", "T"],
            "note_style": "soap",
            "has_comorbidities": False,
        },
    ]
    return json.dumps(examples)


@pytest.fixture
def valid_negative_json():
    """A valid JSON response for negative examples."""
    examples = [
        {
            "text": "Diabetes was ruled out after glucose tolerance test came back normal. No treatment initiated for diabetes.",
            "negative_type": "ruled_out",
        },
        {
            "text": "Patient has a distant history of borderline glucose levels. Currently not on any diabetes medications. No labs ordered.",
            "negative_type": "historical",
        },
    ]
    return json.dumps(examples)


# ── Tests: Valid JSON parsing ────────────────────────────────────────────


class TestValidJSONParsing:
    """Test parsing of well-formed JSON responses."""

    def test_parses_valid_json_array(self, parser, valid_positive_json):
        """A well-formed JSON array should produce accepted examples."""
        results = parser.parse_positive_response(
            response_text=valid_positive_json,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        assert len(results) == 2
        assert all(isinstance(r, dict) for r in results)

    def test_parsed_examples_have_required_fields(self, parser, valid_positive_json):
        """Each parsed positive example should contain all enriched fields."""
        results = parser.parse_positive_response(
            response_text=valid_positive_json,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        required_fields = {
            "id", "text", "icd10_codes", "hcc_codes", "hcc_coefficients",
            "is_positive", "is_risk_adjustable", "meat_elements",
            "note_style", "source", "v28_validated",
        }
        for example in results:
            assert required_fields.issubset(set(example.keys())), (
                f"Missing fields: {required_fields - set(example.keys())}"
            )

    def test_parsed_negative_examples(self, parser, valid_negative_json):
        """Negative examples should be parsed and labelled correctly."""
        results = parser.parse_negative_response(
            response_text=valid_negative_json,
            icd10_code="E11.65",
        )

        assert len(results) == 2
        for example in results:
            assert example["is_positive"] is False
            assert example["is_risk_adjustable"] is False


# ── Tests: Markdown code fence handling ──────────────────────────────────


class TestCodeFenceHandling:
    """Test extraction of JSON from markdown code fences."""

    def test_parses_json_with_code_fence(self, parser):
        """JSON wrapped in ```json ... ``` fences should be extracted."""
        fenced = '```json\n[{"text": "Patient with T2DM. A1C 8.0. Increased metformin to 1000mg daily.", "meat_elements": ["E", "T"], "note_style": "assessment"}]\n```'
        results = parser.parse_positive_response(
            response_text=fenced,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        assert len(results) == 1

    def test_parses_json_with_plain_fence(self, parser):
        """JSON wrapped in plain ``` fences (no language tag) should work."""
        fenced = '```\n[{"text": "DM2 with hyperglycemia documented. Blood sugar 220. Titrated insulin dose.", "meat_elements": ["E", "T"], "note_style": "soap"}]\n```'
        results = parser.parse_positive_response(
            response_text=fenced,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        assert len(results) == 1

    def test_parses_json_with_surrounding_prose(self, parser):
        """JSON array embedded in prose text should be extracted."""
        prose = (
            'Here are the examples:\n\n'
            '[{"text": "Type 2 diabetes mellitus with hyperglycemia. A1C was 9.1 today. '
            'Increased metformin to 2000mg.", "meat_elements": ["E", "T"], "note_style": "assessment"}]\n\n'
            'These examples demonstrate proper MEAT documentation.'
        )
        results = parser.parse_positive_response(
            response_text=prose,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        assert len(results) == 1


# ── Tests: Empty text rejection ──────────────────────────────────────────


class TestEmptyTextRejection:
    """Test that examples with empty text are rejected."""

    def test_rejects_empty_text(self, parser):
        """An example with an empty text field should be rejected."""
        bad_json = json.dumps([
            {"text": "", "meat_elements": ["M"], "note_style": "assessment"},
        ])
        results = parser.parse_positive_response(
            response_text=bad_json,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        assert len(results) == 0

    def test_rejects_missing_text(self, parser):
        """An example with no text key should be rejected."""
        bad_json = json.dumps([
            {"meat_elements": ["M"], "note_style": "assessment"},
        ])
        results = parser.parse_positive_response(
            response_text=bad_json,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        assert len(results) == 0

    def test_rejects_none_text(self, parser):
        """An example with text=None should be rejected."""
        bad_json = json.dumps([
            {"text": None, "meat_elements": ["M"], "note_style": "assessment"},
        ])
        results = parser.parse_positive_response(
            response_text=bad_json,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        assert len(results) == 0


# ── Tests: Text length validation ────────────────────────────────────────


class TestTextLengthValidation:
    """Test minimum and maximum text length enforcement."""

    def test_rejects_text_too_short(self, parser):
        """Text shorter than 20 characters should be rejected."""
        short_json = json.dumps([
            {"text": "Short text.", "meat_elements": ["M"], "note_style": "assessment"},
        ])
        results = parser.parse_positive_response(
            response_text=short_json,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        assert len(results) == 0

    def test_rejects_text_too_long(self, parser):
        """Text longer than 500 characters should be rejected."""
        long_text = "A" * 501
        long_json = json.dumps([
            {"text": long_text, "meat_elements": ["M"], "note_style": "assessment"},
        ])
        results = parser.parse_positive_response(
            response_text=long_json,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        assert len(results) == 0

    def test_accepts_text_at_min_boundary(self, parser):
        """Text at exactly 20 characters should be accepted."""
        text_20 = "A1C 8.5% metformin.x"  # exactly 20 chars (no trailing space to survive strip())
        assert len(text_20) == 20
        boundary_json = json.dumps([
            {"text": text_20, "meat_elements": ["E", "T"], "note_style": "assessment"},
        ])
        results = parser.parse_positive_response(
            response_text=boundary_json,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        assert len(results) == 1

    def test_accepts_text_at_max_boundary(self, parser):
        """Text at exactly 500 characters should be accepted."""
        text_500 = "A" * 500
        boundary_json = json.dumps([
            {"text": text_500, "meat_elements": ["E", "T"], "note_style": "assessment"},
        ])
        results = parser.parse_positive_response(
            response_text=boundary_json,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        assert len(results) == 1


# ── Tests: Invalid MEAT labels ───────────────────────────────────────────


class TestInvalidMEATLabels:
    """Test rejection of examples with invalid MEAT element labels."""

    def test_rejects_missing_meat_elements(self, parser):
        """An example without the meat_elements key should be rejected."""
        bad_json = json.dumps([
            {"text": "Patient has diabetes. A1C elevated at 8.5 percent today.", "note_style": "assessment"},
        ])
        results = parser.parse_positive_response(
            response_text=bad_json,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        assert len(results) == 0

    def test_rejects_empty_meat_elements(self, parser):
        """An example with an empty meat_elements list should be rejected."""
        bad_json = json.dumps([
            {"text": "Patient has diabetes. A1C elevated at 8.5 percent today.", "meat_elements": [], "note_style": "assessment"},
        ])
        results = parser.parse_positive_response(
            response_text=bad_json,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        assert len(results) == 0

    def test_rejects_invalid_meat_letters(self, parser):
        """MEAT elements not in {M, E, A, T} should be rejected."""
        bad_json = json.dumps([
            {"text": "Patient has diabetes. A1C elevated at 8.5 percent today.", "meat_elements": ["X", "Y"], "note_style": "assessment"},
        ])
        results = parser.parse_positive_response(
            response_text=bad_json,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        assert len(results) == 0


# ── Tests: HCC data enrichment ───────────────────────────────────────────


class TestHCCDataEnrichment:
    """Test that valid examples are enriched with HCC metadata."""

    def test_enriched_with_correct_hcc(self, parser, valid_positive_json):
        """Enriched examples should contain the correct HCC code."""
        results = parser.parse_positive_response(
            response_text=valid_positive_json,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        for example in results:
            assert "HCC 37" in example["hcc_codes"]

    def test_enriched_with_coefficient(self, parser, valid_positive_json):
        """Enriched examples should contain the HCC coefficient."""
        results = parser.parse_positive_response(
            response_text=valid_positive_json,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        for example in results:
            assert "HCC 37" in example["hcc_coefficients"]
            assert example["hcc_coefficients"]["HCC 37"] == 0.302

    def test_enriched_with_icd10_code(self, parser, valid_positive_json):
        """Enriched examples should list the ICD-10 code."""
        results = parser.parse_positive_response(
            response_text=valid_positive_json,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        for example in results:
            assert "E11.65" in example["icd10_codes"]

    def test_enriched_positive_flag(self, parser, valid_positive_json):
        """Positive examples should have is_positive=True."""
        results = parser.parse_positive_response(
            response_text=valid_positive_json,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        for example in results:
            assert example["is_positive"] is True
            assert example["is_risk_adjustable"] is True

    def test_enriched_v28_validated_flag(self, parser, valid_positive_json):
        """Enriched examples should have v28_validated=True."""
        results = parser.parse_positive_response(
            response_text=valid_positive_json,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        for example in results:
            assert example["v28_validated"] is True


# ── Tests: Malformed JSON handling ───────────────────────────────────────


class TestMalformedJSONHandling:
    """Test graceful handling of malformed JSON responses."""

    def test_handles_completely_invalid_json(self, parser):
        """A response with no valid JSON should return an empty list."""
        results = parser.parse_positive_response(
            response_text="This is not JSON at all, just plain text.",
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        assert results == []

    def test_handles_empty_response(self, parser):
        """An empty response should return an empty list."""
        results = parser.parse_positive_response(
            response_text="",
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        assert results == []

    def test_handles_truncated_json(self, parser):
        """A truncated JSON response should return whatever was parseable or empty."""
        truncated = '[{"text": "Patient has diabetes.'  # Truncated
        results = parser.parse_positive_response(
            response_text=truncated,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        # Should not raise, should return empty
        assert isinstance(results, list)

    def test_handles_json_with_extra_keys(self, parser):
        """Extra keys in the JSON objects should not cause errors."""
        extra_keys_json = json.dumps([
            {
                "text": "Patient has diabetes with elevated blood sugars. A1C 8.2%. Metformin increased.",
                "meat_elements": ["E", "T"],
                "note_style": "assessment",
                "extra_field": "ignored",
                "another_extra": 42,
            }
        ])
        results = parser.parse_positive_response(
            response_text=extra_keys_json,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        assert len(results) == 1


# ── Tests: Unique ID generation ──────────────────────────────────────────


class TestUniqueIDGeneration:
    """Test that each parsed example receives a unique ID."""

    def test_ids_are_unique(self, parser, valid_positive_json):
        """All IDs in a batch should be unique."""
        results = parser.parse_positive_response(
            response_text=valid_positive_json,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        ids = [r["id"] for r in results]
        assert len(ids) == len(set(ids)), "IDs are not unique"

    def test_positive_id_prefix(self, parser, valid_positive_json):
        """Positive example IDs should start with 'syn_'."""
        results = parser.parse_positive_response(
            response_text=valid_positive_json,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        for example in results:
            assert example["id"].startswith("syn_")

    def test_negative_id_prefix(self, parser, valid_negative_json):
        """Negative example IDs should start with 'neg_'."""
        results = parser.parse_negative_response(
            response_text=valid_negative_json,
            icd10_code="E11.65",
        )

        for example in results:
            assert example["id"].startswith("neg_")

    def test_ids_contain_icd_code(self, parser, valid_positive_json):
        """IDs should contain the ICD-10 code for traceability."""
        results = parser.parse_positive_response(
            response_text=valid_positive_json,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        for example in results:
            assert "E11.65" in example["id"]


# ── Tests: Statistics tracking ───────────────────────────────────────────


class TestStatisticsTracking:
    """Test that the parser tracks accept/reject statistics."""

    def test_stats_after_parsing(self, parser, valid_positive_json):
        """Stats should reflect the number of parsed and accepted examples."""
        parser.parse_positive_response(
            response_text=valid_positive_json,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        stats = parser.get_stats()
        assert stats["total_parsed"] >= 2
        assert stats["total_accepted"] >= 2
        assert "acceptance_rate" in stats

    def test_stats_after_rejection(self, parser):
        """Stats should track rejections."""
        bad_json = json.dumps([
            {"text": "", "meat_elements": ["M"], "note_style": "assessment"},
            {"text": "OK", "meat_elements": ["M"], "note_style": "assessment"},
        ])
        parser.parse_positive_response(
            response_text=bad_json,
            icd10_code="E11.65",
            hcc_code="HCC 37",
        )

        stats = parser.get_stats()
        assert stats["total_rejected"] >= 2  # Both should be rejected (empty + too short)
