"""Tests for MEAT evidence detection in clinical text.

MEAT (Monitoring, Evaluating, Assessing, Treating) documentation is required
by CMS for risk-adjustable HCC diagnoses.  The MEATDetector scans generated
clinical text for the presence of each MEAT component and detects negation
language that may invalidate the documentation.

Tests cover specific clinical phrases and their expected MEAT categorisations.
"""

import pytest

from src.validation.meat_detector import MEATDetector


# ── Fixtures ──────────────────────────────────────────────────────────────


@pytest.fixture
def detector():
    """Create a MEATDetector instance."""
    return MEATDetector()


# ── Tests: Specific clinical phrases ─────────────────────────────────────


class TestSpecificClinicalPhrases:
    """Test specific clinical phrases for expected MEAT detection."""

    def test_a1c_metformin_evaluating_treating(self, detector):
        """'A1C 8.2, increased metformin to 1000mg BID' should detect E=True, T=True."""
        text = "A1C 8.2, increased metformin to 1000mg BID"
        result = detector.detect(text)

        assert result["E"] is True, "A1C should trigger Evaluating"
        assert result["T"] is True, "metformin + mg + BID should trigger Treating"

    def test_bare_problem_list_insufficient(self, detector):
        """'Diabetes per problem list' should have insufficient MEAT (< 2 elements)."""
        text = "Diabetes per problem list"
        result = detector.detect(text)

        assert result["has_sufficient_meat"] is False, (
            "A bare problem list entry should not have sufficient MEAT"
        )

    def test_ruled_out_chf_has_negation(self, detector):
        """'Ruled out CHF, EF normal on echo' should detect negation language."""
        text = "Ruled out CHF, EF normal on echo"
        result = detector.detect(text)

        assert result["has_negation"] is True, (
            "'Ruled out' should be detected as negation"
        )

    def test_continue_lisinopril_monitoring_treating(self, detector):
        """'Continue lisinopril 20mg daily, BP stable' should detect M=True, T=True."""
        text = "Continue lisinopril 20mg daily, BP stable"
        result = detector.detect(text)

        assert result["M"] is True, "BP stable should trigger Monitoring"
        assert result["T"] is True, "lisinopril + mg + daily should trigger Treating"

    def test_sob_pfts_ordered_monitoring_assessing(self, detector):
        """'Patient reports worsening shortness of breath. PFTs ordered.' -> M=True, A=True."""
        text = "Patient reports worsening shortness of breath. PFTs ordered."
        result = detector.detect(text)

        assert result["M"] is True, "'reports' and 'worsening' should trigger Monitoring"
        # PFTs should trigger Evaluating, "ordered" should trigger Assessing
        assert result["A"] is True, "'ordered' should trigger Assessing"

    def test_prognosis_referral_assessing(self, detector):
        """'Discussed prognosis, referred to nephrology' should detect A=True."""
        text = "Discussed prognosis, referred to nephrology"
        result = detector.detect(text)

        assert result["A"] is True, (
            "'discussed' and 'referred to' should trigger Assessing"
        )

    def test_comprehensive_text_all_meat(self, detector):
        """A comprehensive note should detect all four MEAT categories."""
        text = (
            "Patient reports worsening fatigue and weight gain. "
            "A1C 9.1%, eGFR 28, creatinine 2.8. "
            "Assessment: Uncontrolled T2DM with CKD progression. "
            "Plan discussed with patient. Referred to endocrinology. "
            "Increased insulin glargine to 30 units daily. "
            "Continue lisinopril 20mg BID."
        )
        result = detector.detect(text)

        assert result["M"] is True, "reports, worsening, weight should trigger M"
        assert result["E"] is True, "A1C, eGFR, creatinine should trigger E"
        assert result["A"] is True, "assessment, discussed, referred to should trigger A"
        assert result["T"] is True, "increased, insulin, units, daily, mg, BID should trigger T"
        assert result["element_count"] == 4


# ── Tests: Empty and minimal text ────────────────────────────────────────


class TestEmptyText:
    """Test empty and minimal text inputs."""

    def test_empty_text_returns_no_meat(self, detector):
        """Empty text should return no MEAT elements."""
        result = detector.detect("")

        assert result["M"] is False
        assert result["E"] is False
        assert result["A"] is False
        assert result["T"] is False
        assert result["element_count"] == 0
        assert result["has_sufficient_meat"] is False

    def test_none_text_returns_no_meat(self, detector):
        """None text should not raise and should return no MEAT."""
        result = detector.detect(None)

        assert result["element_count"] == 0
        assert result["has_sufficient_meat"] is False

    def test_whitespace_only_returns_no_meat(self, detector):
        """Whitespace-only text should return no MEAT."""
        result = detector.detect("   \n\t  ")

        assert result["element_count"] == 0
        assert result["has_sufficient_meat"] is False


# ── Tests: Individual MEAT elements ──────────────────────────────────────


class TestIndividualMEATElements:
    """Test detection of each MEAT element independently."""

    def test_monitoring_keywords(self, detector):
        """Monitoring keywords should be detected."""
        monitoring_texts = [
            "Patient symptoms stable",
            "BP 130/80 monitored today",
            "Worsening dyspnea reported",
            "Follow-up visit for tracking progression",
            "Weight 185 lbs, reports fatigue",
        ]
        for text in monitoring_texts:
            result = detector.detect(text)
            assert result["M"] is True, f"Expected M=True for: {text}"

    def test_evaluating_keywords(self, detector):
        """Evaluating keywords should be detected."""
        evaluating_texts = [
            "A1C came back at 7.5%",
            "eGFR 45 and creatinine elevated",
            "Echo shows EF 35%",
            "PFTs demonstrate obstruction",
            "Lab results reviewed",
        ]
        for text in evaluating_texts:
            result = detector.detect(text)
            assert result["E"] is True, f"Expected E=True for: {text}"

    def test_assessing_keywords(self, detector):
        """Assessing keywords should be detected."""
        assessing_texts = [
            "Assessment: poorly controlled diabetes",
            "Discussed treatment options with patient",
            "Ordered additional labs for evaluation",
            "Referred to cardiology for further workup",
            "Impression: decompensated heart failure",
        ]
        for text in assessing_texts:
            result = detector.detect(text)
            assert result["A"] is True, f"Expected A=True for: {text}"

    def test_treating_keywords(self, detector):
        """Treating keywords should be detected."""
        treating_texts = [
            "Prescribed metformin 500mg",
            "Started insulin 10 units at bedtime",
            "Increased lisinopril to 20mg daily",
            "Continued current medication regimen",
            "Surgery scheduled for next week",
        ]
        for text in treating_texts:
            result = detector.detect(text)
            assert result["T"] is True, f"Expected T=True for: {text}"


# ── Tests: Negation detection ────────────────────────────────────────────


class TestNegationDetection:
    """Test detection of negation language."""

    def test_ruled_out_detected(self, detector):
        """'Ruled out' should be flagged as negation."""
        result = detector.detect("Ruled out congestive heart failure")
        assert result["has_negation"] is True

    def test_no_evidence_detected(self, detector):
        """'No evidence' should be flagged as negation."""
        result = detector.detect("No evidence of malignancy on imaging")
        assert result["has_negation"] is True

    def test_denies_detected(self, detector):
        """'Denies' should be flagged as negation."""
        result = detector.detect("Patient denies chest pain or dyspnea")
        assert result["has_negation"] is True

    def test_negative_for_detected(self, detector):
        """'Negative for' should be flagged as negation."""
        result = detector.detect("Troponin negative for acute MI")
        assert result["has_negation"] is True

    def test_resolved_detected(self, detector):
        """'Resolved' should be flagged as negation."""
        result = detector.detect("Pneumonia has resolved")
        assert result["has_negation"] is True

    def test_absent_detected(self, detector):
        """'Absent' should be flagged as negation."""
        result = detector.detect("Breath sounds absent on left")
        assert result["has_negation"] is True

    def test_positive_text_no_negation(self, detector):
        """Standard positive clinical text should not trigger negation."""
        text = "Patient has diabetes. A1C 8.5. Increased metformin to 1000mg BID."
        result = detector.detect(text)
        assert result["has_negation"] is False


# ── Tests: Result structure ──────────────────────────────────────────────


class TestResultStructure:
    """Test that the detection result dict has the correct structure."""

    def test_result_has_all_keys(self, detector):
        """The result dict should contain all expected keys."""
        result = detector.detect("Some clinical text with monitoring and treatment")

        expected_keys = {
            "M", "E", "A", "T",
            "elements_found",
            "element_count",
            "has_sufficient_meat",
            "evidence",
            "has_negation",
        }
        assert expected_keys == set(result.keys())

    def test_elements_found_matches_booleans(self, detector):
        """elements_found list should match the M/E/A/T boolean flags."""
        text = "A1C 8.2, increased metformin to 1000mg BID"
        result = detector.detect(text)

        expected_elements = []
        if result["M"]:
            expected_elements.append("M")
        if result["E"]:
            expected_elements.append("E")
        if result["A"]:
            expected_elements.append("A")
        if result["T"]:
            expected_elements.append("T")

        assert result["elements_found"] == expected_elements

    def test_element_count_matches_found(self, detector):
        """element_count should equal the length of elements_found."""
        text = "A1C 8.2, increased metformin. Assessment: continue current plan."
        result = detector.detect(text)

        assert result["element_count"] == len(result["elements_found"])

    def test_sufficient_meat_threshold(self, detector):
        """has_sufficient_meat should be True when >= 2 elements are present."""
        # This text should trigger at least E and T
        text = "A1C 8.2%, increased metformin to 1000mg BID"
        result = detector.detect(text)

        if result["element_count"] >= 2:
            assert result["has_sufficient_meat"] is True
        else:
            assert result["has_sufficient_meat"] is False

    def test_evidence_dict_structure(self, detector):
        """The evidence dict should map M/E/A/T to lists of matched phrases."""
        text = "A1C 8.2, BP stable"
        result = detector.detect(text)

        assert isinstance(result["evidence"], dict)
        assert set(result["evidence"].keys()) == {"M", "E", "A", "T"}
        for key, phrases in result["evidence"].items():
            assert isinstance(phrases, list)


# ── Tests: Batch validation ──────────────────────────────────────────────


class TestBatchValidation:
    """Test validate_batch for multiple examples."""

    def test_batch_report_has_required_keys(self, detector):
        """The batch report should contain all expected keys."""
        examples = [
            {"text": "A1C 8.2. Increased metformin to 1000mg BID."},
            {"text": "Diabetes per problem list."},
        ]
        report = detector.validate_batch(examples)

        required_keys = {
            "total",
            "sufficient_meat",
            "insufficient_meat",
            "meat_rate",
            "element_distribution",
            "negation_count",
            "avg_element_count",
            "insufficient_examples",
        }
        assert required_keys.issubset(set(report.keys()))

    def test_batch_total_matches_input(self, detector):
        """Report total should match the number of input examples."""
        examples = [
            {"text": "A1C 8.2. Metformin increased."},
            {"text": "BP stable. Continue lisinopril 20mg daily."},
            {"text": "Problem list only."},
        ]
        report = detector.validate_batch(examples)

        assert report["total"] == 3

    def test_batch_empty_input(self, detector):
        """An empty example list should produce a zero report."""
        report = detector.validate_batch([])

        assert report["total"] == 0
        assert report["sufficient_meat"] == 0
        assert report["meat_rate"] == 0.0

    def test_batch_element_distribution_tracked(self, detector):
        """The element_distribution should count how many examples have each element."""
        examples = [
            {"text": "A1C 8.2. Increased metformin to 1000mg BID."},
            {"text": "BP stable. Continue lisinopril 20mg daily."},
        ]
        report = detector.validate_batch(examples)

        dist = report["element_distribution"]
        assert isinstance(dist, dict)
        assert set(dist.keys()) == {"M", "E", "A", "T"}
        # At minimum, some elements should be detected
        assert sum(dist.values()) > 0

    def test_batch_insufficient_examples_tracked(self, detector):
        """Indices of examples with insufficient MEAT should be tracked."""
        examples = [
            {"text": "A1C 8.2. Increased metformin to 1000mg BID."},  # Should pass (E + T)
            {"text": "Problem list."},  # Should fail (insufficient MEAT)
        ]
        report = detector.validate_batch(examples)

        # Index 1 should be in insufficient_examples
        assert 1 in report["insufficient_examples"]
