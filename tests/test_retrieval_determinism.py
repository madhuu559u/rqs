"""Unit tests ensuring the retrieval pipeline is deterministic.

Covers CandidateReranker from ra_engine/retrieval/reranker.py, verifying
cosine similarity, section parsing, deterministic output ordering, section
boosting, TF-IDF passthrough sorting, and empty-input handling.

All tests use inline mock data and do not require embedding models, OpenAI
keys, or external files.
"""

from __future__ import annotations

import math
from unittest.mock import patch

import pytest

from ra_engine.retrieval.candidate_gen import CandidateICD
from ra_engine.retrieval.reranker import CandidateReranker


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_candidate(
    icd_code: str = "E11.65",
    description: str = "Type 2 diabetes mellitus with hyperglycemia",
    source_hcc: str = "HCC37",
    relevance_score: float = 0.5,
    source: str = "tfidf",
) -> CandidateICD:
    return CandidateICD(
        icd_code=icd_code,
        description=description,
        source_hcc=source_hcc,
        relevance_score=relevance_score,
        source=source,
    )


def _force_tfidf_backend() -> CandidateReranker:
    """Create a reranker that always uses the TF-IDF passthrough backend
    (no embedding models loaded), regardless of what is installed."""
    reranker = CandidateReranker.__new__(CandidateReranker)
    reranker._openai_api_key = None
    reranker._local_model = None
    reranker._embedding_backend = "tfidf"
    return reranker


# =====================================================================
# 1. _cosine_similarity gives correct results for known vectors
# =====================================================================

class TestCosineSimilarity:
    """Static method _cosine_similarity should compute standard cosine sim."""

    def test_identical_vectors(self):
        vec = [1.0, 2.0, 3.0]
        sim = CandidateReranker._cosine_similarity(vec, vec)
        assert math.isclose(sim, 1.0, abs_tol=1e-9)

    def test_orthogonal_vectors(self):
        a = [1.0, 0.0, 0.0]
        b = [0.0, 1.0, 0.0]
        sim = CandidateReranker._cosine_similarity(a, b)
        assert math.isclose(sim, 0.0, abs_tol=1e-9)

    def test_opposite_vectors(self):
        a = [1.0, 0.0]
        b = [-1.0, 0.0]
        sim = CandidateReranker._cosine_similarity(a, b)
        assert math.isclose(sim, -1.0, abs_tol=1e-9)

    def test_known_vectors(self):
        a = [1.0, 2.0, 3.0]
        b = [4.0, 5.0, 6.0]
        # dot = 32, |a| = sqrt(14), |b| = sqrt(77)
        expected = 32.0 / (math.sqrt(14) * math.sqrt(77))
        sim = CandidateReranker._cosine_similarity(a, b)
        assert math.isclose(sim, expected, abs_tol=1e-9)

    def test_zero_vector_returns_zero(self):
        a = [0.0, 0.0, 0.0]
        b = [1.0, 2.0, 3.0]
        sim = CandidateReranker._cosine_similarity(a, b)
        assert sim == 0.0

    def test_mismatched_lengths_raises(self):
        with pytest.raises(ValueError, match="Vector length mismatch"):
            CandidateReranker._cosine_similarity([1.0, 2.0], [1.0])

    def test_single_element_vectors(self):
        sim = CandidateReranker._cosine_similarity([3.0], [4.0])
        assert math.isclose(sim, 1.0, abs_tol=1e-9)

    def test_negative_values(self):
        a = [-1.0, -2.0]
        b = [-3.0, -4.0]
        # Same direction in negative quadrant -- cosine sim should be 1.0
        dot = (-1.0) * (-3.0) + (-2.0) * (-4.0)  # = 11
        norm_a = math.sqrt(5)
        norm_b = math.sqrt(25)
        expected = dot / (norm_a * norm_b)
        sim = CandidateReranker._cosine_similarity(a, b)
        assert math.isclose(sim, expected, abs_tol=1e-9)


# =====================================================================
# 2. _parse_sections returns consistent sections
# =====================================================================

class TestParseSections:
    """_parse_sections should detect and label clinical note sections."""

    def test_returns_list_of_tuples(self):
        reranker = _force_tfidf_backend()
        note = """\
Assessment and Plan:
Diabetes well controlled.

Social History:
Non-smoker.
"""
        sections = reranker._parse_sections(note)
        assert isinstance(sections, list)
        for item in sections:
            assert len(item) == 3  # (name, text, boost)

    def test_assessment_plan_detected(self):
        reranker = _force_tfidf_backend()
        note = """\
Assessment and Plan:
Continue current medications.
"""
        sections = reranker._parse_sections(note)
        section_names = [s[0].lower() for s in sections]
        assert any("assessment" in n for n in section_names)

    def test_multiple_sections_detected(self):
        reranker = _force_tfidf_backend()
        note = """\
History of Present Illness:
Patient presents with chest pain.

Assessment and Plan:
Rule out ACS.

Social History:
Non-smoker.
"""
        sections = reranker._parse_sections(note)
        assert len(sections) >= 2

    def test_empty_note_returns_empty(self):
        reranker = _force_tfidf_backend()
        sections = reranker._parse_sections("")
        assert sections == []

    def test_no_headers_returns_empty(self):
        reranker = _force_tfidf_backend()
        note = "Patient has diabetes. Takes metformin. Doing well."
        sections = reranker._parse_sections(note)
        assert sections == []

    def test_deterministic_across_calls(self):
        """Two calls with the same input produce identical results."""
        reranker = _force_tfidf_backend()
        note = """\
Chief Complaint:
Shortness of breath.

Assessment and Plan:
Heart failure management.
"""
        sections1 = reranker._parse_sections(note)
        sections2 = reranker._parse_sections(note)
        assert sections1 == sections2


# =====================================================================
# 3. Two calls to rerank() with same inputs give identical output
# =====================================================================

class TestRerankDeterminism:
    """rerank() must be deterministic for the same inputs."""

    def test_identical_output_on_repeated_calls(self):
        reranker = _force_tfidf_backend()
        candidates = [
            _make_candidate("E11.65", "Type 2 diabetes with hyperglycemia", "HCC37", 0.8),
            _make_candidate("E11.9", "Type 2 diabetes without complications", "HCC38", 0.6),
            _make_candidate("I50.22", "Chronic systolic heart failure", "HCC221", 0.7),
        ]
        note = """\
Assessment and Plan:
1. Type 2 diabetes mellitus
2. Heart failure
"""
        result1 = reranker.rerank(candidates, note, top_k=10)
        result2 = reranker.rerank(candidates, note, top_k=10)

        assert len(result1) == len(result2)
        for r1, r2 in zip(result1, result2):
            assert r1.icd_code == r2.icd_code
            assert r1.relevance_score == r2.relevance_score

    def test_order_stability(self):
        """Candidates with equal scores should have a stable tiebreaker (icd_code)."""
        reranker = _force_tfidf_backend()
        candidates = [
            _make_candidate("Z99.99", "Other dependence on machines", "HCC999", 0.5),
            _make_candidate("A01.00", "Typhoid fever, unspecified", "HCC888", 0.5),
        ]
        note = "Some clinical note text."

        result = reranker.rerank(candidates, note, top_k=10)
        # With equal scores, ICD codes sort alphabetically for determinism
        codes = [c.icd_code for c in result]
        assert codes == sorted(codes)


# =====================================================================
# 4. Section boost: candidate in Assessment/Plan scores higher
# =====================================================================

class TestSectionBoost:
    """Candidates mentioned in Assessment/Plan should score higher than
    the same candidate mentioned only in Social History."""

    def test_assessment_plan_boost(self):
        reranker = _force_tfidf_backend()
        # Candidate whose description keywords appear in Assessment/Plan
        cand_in_ap = _make_candidate(
            "E11.65", "Type 2 diabetes mellitus with hyperglycemia", "HCC37", 0.5,
        )
        # Candidate whose description keywords appear only in Social History
        cand_in_sh = _make_candidate(
            "F10.20", "Alcohol dependence, uncomplicated", "HCC55", 0.5,
        )

        note = """\
Assessment and Plan:
Type 2 diabetes mellitus with hyperglycemia, poorly controlled.

Social History:
Alcohol dependence, uncomplicated. Patient drinks daily.
"""
        result = reranker.rerank([cand_in_ap, cand_in_sh], note, top_k=10)

        # The diabetes candidate should be ranked first because Assessment/Plan
        # gets a higher section boost than Social History
        assert len(result) == 2
        assert result[0].icd_code == "E11.65"
        assert result[0].relevance_score >= result[1].relevance_score


# =====================================================================
# 5. TF-IDF passthrough mode sorts by relevance_score correctly
# =====================================================================

class TestTfidfPassthrough:
    """In TF-IDF passthrough mode (no embedding backend), rerank should
    sort candidates by their existing relevance_score descending."""

    def test_sorted_by_relevance_score(self):
        reranker = _force_tfidf_backend()
        candidates = [
            _make_candidate("C01", "Some disease A", "HCC1", 0.3),
            _make_candidate("C02", "Some disease B", "HCC2", 0.9),
            _make_candidate("C03", "Some disease C", "HCC3", 0.6),
        ]
        note = "Simple clinical note."

        result = reranker.rerank(candidates, note, top_k=10)
        scores = [c.relevance_score for c in result]
        # Scores should be in non-increasing order
        assert scores == sorted(scores, reverse=True)

    def test_top_k_respected(self):
        reranker = _force_tfidf_backend()
        candidates = [
            _make_candidate(f"C{i:02d}", f"Disease {i}", f"HCC{i}", 1.0 - i * 0.1)
            for i in range(20)
        ]
        note = "Clinical note."

        result = reranker.rerank(candidates, note, top_k=5)
        assert len(result) <= 5

    def test_passthrough_preserves_candidate_fields(self):
        reranker = _force_tfidf_backend()
        cand = _make_candidate("E11.65", "Type 2 diabetes", "HCC37", 0.8, "tfidf")
        result = reranker.rerank([cand], "Some note.", top_k=10)
        assert len(result) == 1
        assert result[0].icd_code == "E11.65"
        assert result[0].description == "Type 2 diabetes"
        assert result[0].source_hcc == "HCC37"
        assert result[0].source == "tfidf"


# =====================================================================
# 6. Empty candidates returns empty
# =====================================================================

class TestEmptyInput:
    """rerank() with empty inputs should return an empty list."""

    def test_empty_candidates(self):
        reranker = _force_tfidf_backend()
        result = reranker.rerank([], "Some note text.", top_k=10)
        assert result == []

    def test_single_candidate_passes_through(self):
        reranker = _force_tfidf_backend()
        cand = _make_candidate("E11.65", "Type 2 diabetes", "HCC37", 0.8)
        result = reranker.rerank([cand], "Some note.", top_k=10)
        assert len(result) == 1
        assert result[0].icd_code == "E11.65"


# =====================================================================
# 7. Additional determinism and robustness tests
# =====================================================================

class TestAdditionalDeterminism:
    """Extra tests to ensure robust deterministic behavior."""

    def test_backend_property(self):
        reranker = _force_tfidf_backend()
        assert reranker.embedding_backend == "tfidf"

    def test_repr_does_not_crash(self):
        reranker = _force_tfidf_backend()
        r = repr(reranker)
        assert "CandidateReranker" in r

    def test_many_candidates_deterministic(self):
        """50 candidates reranked twice produce identical ordering."""
        reranker = _force_tfidf_backend()
        import random
        rng = random.Random(42)
        candidates = [
            _make_candidate(
                f"C{i:03d}", f"Disease description {i}", f"HCC{i}",
                round(rng.random(), 4),
            )
            for i in range(50)
        ]
        note = """\
Assessment and Plan:
Multiple conditions being managed.
"""
        r1 = reranker.rerank(candidates, note, top_k=10)
        r2 = reranker.rerank(candidates, note, top_k=10)
        assert [c.icd_code for c in r1] == [c.icd_code for c in r2]
        assert [c.relevance_score for c in r1] == [c.relevance_score for c in r2]

    def test_section_boost_absent_when_no_sections(self):
        """Without section headers, no boost should be applied -- scores
        reflect only TF-IDF relevance_score (clamped to [0, 1])."""
        reranker = _force_tfidf_backend()
        candidates = [
            _make_candidate("E11.65", "diabetes", "HCC37", 0.8),
            _make_candidate("I50.22", "heart failure", "HCC221", 0.6),
        ]
        note = "Patient has diabetes and heart failure."
        result = reranker.rerank(candidates, note, top_k=10)
        # Without sections, ordering should follow raw relevance_score
        assert result[0].icd_code == "E11.65"
        assert result[1].icd_code == "I50.22"
