"""Tests for the prediction pipeline.

Tests both the ML-based HCCPredictor (predict.py) and the LLM-based
OpenAIHCCExtractor (predict_openai.py).  All external dependencies
(model files, API calls) are mocked.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pytest

from hcc_bench_v28.utils import normalize_icd
from hcc_bench_v28.apply_v28_hierarchy import apply_hierarchy, get_suppressed_hccs


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_hierarchy():
    """Minimal hierarchy dict for prediction tests."""
    return {
        "groups": {
            "Diabetes": {
                "ordered_hccs": ["HCC35", "HCC36", "HCC37", "HCC38"],
                "description": "Diabetes hierarchy",
            },
            "Heart_Failure": {
                "ordered_hccs": ["HCC221", "HCC222", "HCC223", "HCC224"],
                "description": "Heart failure hierarchy",
            },
        }
    }


@pytest.fixture
def mock_icd_to_hcc():
    """Minimal ICD -> HCC payable mapping."""
    return {
        "E1165": ["HCC38"],
        "E1121": ["HCC37"],
        "I5022": ["HCC222"],
        "I5032": ["HCC224"],
        "N184": ["HCC329"],
    }


@pytest.fixture
def mock_hcc_labels():
    """Minimal HCC code -> description mapping."""
    return {
        "HCC 37": "Diabetes with Chronic Complications",
        "HCC 38": "Diabetes without Complication",
        "HCC 222": "Heart Failure, High Severity",
        "HCC 224": "Heart Failure, Low Severity",
        "HCC 329": "CKD Stage 4",
        "HCC37": "Diabetes with Chronic Complications",
        "HCC38": "Diabetes without Complication",
        "HCC222": "Heart Failure, High Severity",
        "HCC224": "Heart Failure, Low Severity",
        "HCC329": "CKD Stage 4",
    }


# ===================================================================
# Tests: normalize_icd utility
# ===================================================================

class TestNormalizeICD:
    """Test the ICD normalization used across prediction modules."""

    def test_basic_normalization(self):
        assert normalize_icd("E11.65") == "E1165"

    def test_uppercase_conversion(self):
        assert normalize_icd("e11.65") == "E1165"

    def test_whitespace_stripping(self):
        assert normalize_icd("  E11.65  ") == "E1165"

    def test_no_dots_code(self):
        assert normalize_icd("E1165") == "E1165"

    def test_non_string_returns_empty(self):
        assert normalize_icd(None) == ""
        assert normalize_icd(42) == ""

    def test_empty_string(self):
        assert normalize_icd("") == ""


# ===================================================================
# Tests: hierarchy applied to predictions
# ===================================================================

class TestHierarchyInPredictions:
    """Verify hierarchy suppression works correctly on prediction sets."""

    def test_prediction_with_no_hierarchy_conflict(self, mock_hierarchy):
        """Single HCC per group -- no suppression."""
        raw_hccs = {"HCC37", "HCC222", "HCC329"}
        final = apply_hierarchy(raw_hccs, mock_hierarchy)
        assert final == raw_hccs

    def test_prediction_with_hierarchy_conflict(self, mock_hierarchy):
        """Two HCCs in same group -- lower suppressed."""
        raw_hccs = {"HCC37", "HCC38", "HCC222"}
        final = apply_hierarchy(raw_hccs, mock_hierarchy)
        assert "HCC37" in final
        assert "HCC38" not in final
        assert "HCC222" in final

    def test_suppression_audit_trail(self, mock_hierarchy):
        """get_suppressed_hccs should report what was suppressed and by whom."""
        raw_hccs = {"HCC37", "HCC38", "HCC221", "HCC224"}
        trail = get_suppressed_hccs(raw_hccs, mock_hierarchy)
        assert trail["HCC38"] == "HCC37"
        assert trail["HCC224"] == "HCC221"


# ===================================================================
# Tests: HCCPredictor initialization (mocked)
# ===================================================================

class TestHCCPredictorInit:
    """Test that HCCPredictor initializes properly with mocked deps."""

    def test_rejects_invalid_model_type(self):
        """model_type must be 'tfidf' or 'transformer'."""
        from hcc_bench_v28.predict import HCCPredictor
        with pytest.raises(ValueError, match="model_type must be"):
            HCCPredictor(model_type="invalid")

    @patch("hcc_bench_v28.predict.load_config")
    @patch("hcc_bench_v28.predict.load_hierarchy")
    @patch("hcc_bench_v28.predict.load_icd_to_hcc_payable")
    @patch("hcc_bench_v28.predict.load_payable_hcc_labels")
    def test_tfidf_init_with_missing_model_files(
        self,
        mock_load_hcc_labels,
        mock_load_icd_hcc,
        mock_load_hier,
        mock_load_config,
        tmp_path,
        mock_hierarchy,
        mock_icd_to_hcc,
    ):
        """Should raise FileNotFoundError when model files are missing."""
        from hcc_bench_v28.predict import HCCPredictor

        mock_load_config.return_value = {
            "paths": {
                "models_dir": str(tmp_path / "models"),
                "output_dir": str(tmp_path / "output"),
                "reference_dir": str(tmp_path / "reference"),
            },
            "infrastructure": {"device": "cpu"},
        }
        mock_load_hier.return_value = mock_hierarchy
        mock_load_icd_hcc.return_value = mock_icd_to_hcc
        mock_load_hcc_labels.return_value = {
            "HCC37": 0,
            "HCC38": 1,
            "HCC222": 2,
            "idx_to_hcc": {"0": "HCC37", "1": "HCC38", "2": "HCC222"},
            "num_labels": 3,
        }

        # Model directory does not exist, so _load_tfidf_model should fail
        with pytest.raises(FileNotFoundError):
            HCCPredictor(model_type="tfidf")


# ===================================================================
# Tests: HCCPredictor.predict (mocked model)
# ===================================================================

class TestHCCPredictorPredict:
    """Test prediction output structure with a fully mocked predictor."""

    @pytest.fixture
    def mock_predictor(self, mock_hierarchy, mock_icd_to_hcc):
        """Create a predictor-like object with mocked internals."""
        from hcc_bench_v28.predict import HCCPredictor

        # We build the object manually to avoid file I/O
        predictor = object.__new__(HCCPredictor)
        predictor.model_type = "tfidf"
        predictor.config = {"infrastructure": {"device": "cpu"}}
        predictor.hierarchy = mock_hierarchy
        predictor.icd_to_hcc = mock_icd_to_hcc
        predictor.label_names = ["HCC37", "HCC38", "HCC222", "HCC224", "HCC329"]
        predictor.label_to_idx = {n: i for i, n in enumerate(predictor.label_names)}
        predictor.num_labels = len(predictor.label_names)
        predictor.thresholds = np.array([0.5, 0.5, 0.5, 0.5, 0.5])

        # Build reverse mapping HCC -> ICDs
        predictor._hcc_to_icds = {}
        for icd, hccs in mock_icd_to_hcc.items():
            for hcc in hccs:
                predictor._hcc_to_icds.setdefault(hcc, []).append(icd)

        return predictor

    def test_predict_returns_correct_keys(self, mock_predictor):
        """The predict() result should contain all expected keys."""
        # Mock the internal probability computation
        # Probabilities: HCC37=0.9, HCC38=0.8, HCC222=0.7, HCC224=0.1, HCC329=0.1
        mock_predictor._get_probabilities = MagicMock(
            return_value=np.array([0.9, 0.8, 0.7, 0.1, 0.1])
        )
        result = mock_predictor.predict("Some clinical text here.")

        expected_keys = {
            "payable_hccs_final",
            "hcc_to_icd_evidence",
            "payable_hccs_raw",
            "hierarchy_suppressions",
            "confidence_scores",
            "all_probabilities",
        }
        assert expected_keys == set(result.keys())

    def test_predict_applies_hierarchy(self, mock_predictor):
        """HCC37 and HCC38 both above threshold -- HCC38 should be suppressed."""
        mock_predictor._get_probabilities = MagicMock(
            return_value=np.array([0.9, 0.8, 0.7, 0.1, 0.1])
        )
        result = mock_predictor.predict("Some clinical text here.")

        # Raw should have HCC37, HCC38, HCC222 (all above 0.5)
        assert "HCC37" in result["payable_hccs_raw"]
        assert "HCC38" in result["payable_hccs_raw"]
        assert "HCC222" in result["payable_hccs_raw"]

        # Final should suppress HCC38 (lower than HCC37 in Diabetes group)
        assert "HCC37" in result["payable_hccs_final"]
        assert "HCC38" not in result["payable_hccs_final"]
        assert "HCC222" in result["payable_hccs_final"]

    def test_predict_hierarchy_suppressions_audit(self, mock_predictor):
        """hierarchy_suppressions should record what was removed."""
        mock_predictor._get_probabilities = MagicMock(
            return_value=np.array([0.9, 0.8, 0.7, 0.1, 0.1])
        )
        result = mock_predictor.predict("Some clinical text here.")

        suppressions = result["hierarchy_suppressions"]
        assert len(suppressions) >= 1
        suppressed_codes = {s["suppressed"] for s in suppressions}
        assert "HCC38" in suppressed_codes

    def test_predict_empty_text(self, mock_predictor):
        """Empty text should return empty lists without error."""
        result = mock_predictor.predict("")

        assert result["payable_hccs_final"] == []
        assert result["payable_hccs_raw"] == []
        assert result["hcc_to_icd_evidence"] == {}

    def test_predict_all_below_threshold(self, mock_predictor):
        """When all probabilities are below threshold, results are empty."""
        mock_predictor._get_probabilities = MagicMock(
            return_value=np.array([0.1, 0.1, 0.1, 0.1, 0.1])
        )
        result = mock_predictor.predict("Some text.")

        assert result["payable_hccs_final"] == []
        assert result["payable_hccs_raw"] == []

    def test_predict_evidence_mapping(self, mock_predictor):
        """hcc_to_icd_evidence should map final HCCs to relevant ICDs."""
        mock_predictor._get_probabilities = MagicMock(
            return_value=np.array([0.9, 0.1, 0.7, 0.1, 0.9])
        )
        result = mock_predictor.predict("Some text.")

        # HCC37 (above threshold), HCC222 (above), HCC329 (above)
        evidence = result["hcc_to_icd_evidence"]
        assert "HCC37" in evidence
        assert "HCC329" in evidence


# ===================================================================
# Tests: OpenAIHCCExtractor._post_process (mocked)
# ===================================================================

class TestOpenAIPostProcess:
    """Test the _post_process method on the OpenAI extractor."""

    @pytest.fixture
    def mock_extractor(self, mock_hierarchy, mock_icd_to_hcc, mock_hcc_labels):
        """Create a minimal extractor with mocked reference data."""
        from hcc_bench_v28.predict_openai import OpenAIHCCExtractor

        extractor = object.__new__(OpenAIHCCExtractor)
        extractor.model = "gpt-4o-test"
        extractor.hierarchy = mock_hierarchy
        extractor.icd_to_hcc = mock_icd_to_hcc
        extractor.hcc_labels = mock_hcc_labels
        extractor._valid_icds = set(mock_icd_to_hcc.keys())

        # Build reverse HCC -> ICDs
        extractor._hcc_to_icds = {}
        for icd, hccs in mock_icd_to_hcc.items():
            for hcc in hccs:
                extractor._hcc_to_icds.setdefault(hcc, []).append(icd)

        return extractor

    def test_post_process_valid_conditions(self, mock_extractor):
        """Valid ICD codes should be validated and mapped to HCCs."""
        parsed = {
            "conditions": [
                {
                    "icd10_code": "E11.21",
                    "description": "Type 2 DM with nephropathy",
                    "clinical_evidence": "A1C 8.2%",
                    "confidence": "high",
                },
            ],
            "negative_findings": [],
        }
        result = mock_extractor._post_process(parsed)

        assert "HCC37" in result["payable_hccs_raw"]
        assert "HCC37" in result["payable_hccs_final"]
        assert "E1121" in result["all_icd_codes"]

    def test_post_process_applies_hierarchy(self, mock_extractor):
        """When two HCCs in same group are extracted, hierarchy suppression applies."""
        parsed = {
            "conditions": [
                {
                    "icd10_code": "E11.21",
                    "description": "DM with nephropathy",
                    "clinical_evidence": "A1C 8.2%",
                    "confidence": "high",
                },
                {
                    "icd10_code": "E11.65",
                    "description": "DM with hyperglycemia",
                    "clinical_evidence": "glucose 350",
                    "confidence": "high",
                },
            ],
            "negative_findings": [],
        }
        result = mock_extractor._post_process(parsed)

        # HCC37 (from E11.21) should suppress HCC38 (from E11.65)
        assert "HCC37" in result["payable_hccs_final"]
        assert "HCC38" not in result["payable_hccs_final"]

    def test_post_process_invalid_icd(self, mock_extractor):
        """An ICD not in the payable set should be marked as non-validated."""
        parsed = {
            "conditions": [
                {
                    "icd10_code": "Z99.99",
                    "description": "Not a real condition",
                    "clinical_evidence": "N/A",
                    "confidence": "low",
                },
            ],
            "negative_findings": [],
        }
        result = mock_extractor._post_process(parsed)

        assert result["payable_hccs_final"] == []
        assert len(result["conditions_detail"]) == 1
        assert result["conditions_detail"][0]["validated"] is False

    def test_post_process_empty_conditions(self, mock_extractor):
        """Empty conditions list should yield empty results."""
        parsed = {"conditions": [], "negative_findings": ["No CHF"]}
        result = mock_extractor._post_process(parsed)

        assert result["payable_hccs_final"] == []
        assert result["payable_hccs_raw"] == []
        assert result["negative_findings"] == ["No CHF"]

    def test_post_process_non_dict_condition_skipped(self, mock_extractor):
        """Non-dict items in conditions list should be silently skipped."""
        parsed = {
            "conditions": [
                "not a dict",
                {
                    "icd10_code": "E11.21",
                    "description": "DM nephropathy",
                    "clinical_evidence": "labs",
                    "confidence": "high",
                },
            ],
            "negative_findings": [],
        }
        result = mock_extractor._post_process(parsed)

        # Only the valid dict condition should produce results
        assert len(result["conditions_detail"]) == 1
        assert "HCC37" in result["payable_hccs_final"]

    def test_post_process_result_structure(self, mock_extractor):
        """Result should contain all expected keys."""
        parsed = {"conditions": [], "negative_findings": []}
        result = mock_extractor._post_process(parsed)

        expected_keys = {
            "payable_hccs_final",
            "payable_hccs_raw",
            "hcc_to_icd_evidence",
            "all_icd_codes",
            "hierarchy_suppressions",
            "conditions_detail",
            "negative_findings",
            "model",
        }
        assert expected_keys == set(result.keys())
        assert result["model"] == "gpt-4o-test"

    def test_post_process_hierarchy_suppressions_audit(self, mock_extractor):
        """hierarchy_suppressions should detail what was suppressed."""
        parsed = {
            "conditions": [
                {"icd10_code": "E11.21", "description": "DM", "clinical_evidence": "a", "confidence": "high"},
                {"icd10_code": "E11.65", "description": "DM", "clinical_evidence": "b", "confidence": "high"},
            ],
            "negative_findings": [],
        }
        result = mock_extractor._post_process(parsed)

        suppressions = result["hierarchy_suppressions"]
        assert len(suppressions) >= 1
        suppressed_codes = {s["suppressed"] for s in suppressions}
        assert "HCC38" in suppressed_codes


# ===================================================================
# Tests: OpenAIHCCExtractor._parse_response
# ===================================================================

class TestParseResponse:
    """Test the JSON parsing logic on the OpenAI extractor."""

    @pytest.fixture
    def parser(self):
        """Create a minimal extractor for parsing tests."""
        from hcc_bench_v28.predict_openai import OpenAIHCCExtractor
        obj = object.__new__(OpenAIHCCExtractor)
        obj.model = "test"
        return obj

    def test_parse_valid_json(self, parser):
        raw = '{"conditions": [{"icd10_code": "E11.65"}], "negative_findings": []}'
        result = parser._parse_response(raw)
        assert result["conditions"][0]["icd10_code"] == "E11.65"

    def test_parse_json_with_code_fences(self, parser):
        raw = '```json\n{"conditions": [], "negative_findings": []}\n```'
        result = parser._parse_response(raw)
        assert result == {"conditions": [], "negative_findings": []}

    def test_parse_json_with_trailing_comma(self, parser):
        raw = '{"conditions": [{"icd10_code": "E11.65",}], "negative_findings": []}'
        result = parser._parse_response(raw)
        assert "conditions" in result

    def test_parse_invalid_json_returns_fallback(self, parser):
        raw = "this is not json at all"
        result = parser._parse_response(raw)
        assert result == {"conditions": [], "negative_findings": []}
