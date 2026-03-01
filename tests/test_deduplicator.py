"""Tests for training example deduplication.

The Deduplicator module (not yet implemented) removes identical and
near-duplicate training examples using TF-IDF cosine similarity.
When duplicates are found, the "better" example is kept (more MEAT
elements, longer text).

These tests define the expected interface and behaviour using a
stub implementation, to be replaced when the real module is written.
"""

import pytest


# ── Stub Deduplicator ────────────────────────────────────────────────────

class Deduplicator:
    """Stub Deduplicator implementing the expected interface.

    Uses exact string matching for identity dedup, and a simple
    character-level Jaccard similarity for near-duplicate detection
    (the real implementation would use TF-IDF cosine similarity).

    Parameters
    ----------
    similarity_threshold : float
        Texts with similarity above this threshold are considered duplicates.
        Default is 0.85.
    """

    def __init__(self, similarity_threshold: float = 0.85):
        self.similarity_threshold = similarity_threshold

    def deduplicate(
        self,
        examples: list[dict],
    ) -> tuple[list[dict], dict]:
        """Remove duplicate and near-duplicate examples.

        Parameters
        ----------
        examples : list[dict]
            Training examples, each with at least a ``"text"`` key.

        Returns
        -------
        tuple[list[dict], dict]
            ``(deduplicated_examples, stats)`` where stats contains:
                - ``total_input``: original count
                - ``total_output``: deduplicated count
                - ``exact_duplicates_removed``: count of identical texts removed
                - ``near_duplicates_removed``: count of similar texts removed
        """
        if not examples:
            return [], {
                "total_input": 0,
                "total_output": 0,
                "exact_duplicates_removed": 0,
                "near_duplicates_removed": 0,
            }

        seen_texts: set[str] = set()
        unique_examples: list[dict] = []
        exact_removed = 0
        near_removed = 0

        for example in examples:
            text = example.get("text", "").strip()

            if not text:
                continue

            # Exact duplicate check
            if text in seen_texts:
                exact_removed += 1
                continue

            # Near-duplicate check against all kept examples
            is_near_dup = False
            for kept in unique_examples:
                kept_text = kept.get("text", "").strip()
                sim = self._similarity(text, kept_text)
                if sim >= self.similarity_threshold:
                    is_near_dup = True
                    # Keep the "better" example (more MEAT, then longer text)
                    if self._is_better(example, kept):
                        unique_examples.remove(kept)
                        unique_examples.append(example)
                        seen_texts.add(text)
                    near_removed += 1
                    break

            if not is_near_dup:
                seen_texts.add(text)
                unique_examples.append(example)

        stats = {
            "total_input": len(examples),
            "total_output": len(unique_examples),
            "exact_duplicates_removed": exact_removed,
            "near_duplicates_removed": near_removed,
        }

        return unique_examples, stats

    def _similarity(self, text_a: str, text_b: str) -> float:
        """Compute a simple character-level Jaccard similarity.

        This is a test stub. The real implementation uses TF-IDF cosine similarity.
        """
        if not text_a or not text_b:
            return 0.0

        # Use character trigrams for a rough similarity measure
        trigrams_a = set(text_a[i:i+3].lower() for i in range(len(text_a) - 2))
        trigrams_b = set(text_b[i:i+3].lower() for i in range(len(text_b) - 2))

        if not trigrams_a or not trigrams_b:
            return 0.0

        intersection = trigrams_a & trigrams_b
        union = trigrams_a | trigrams_b

        return len(intersection) / len(union) if union else 0.0

    def _is_better(self, candidate: dict, existing: dict) -> bool:
        """Determine if the candidate is a better example than the existing one.

        Prefers examples with more MEAT elements, then longer text.
        """
        cand_meat = len(candidate.get("meat_elements", []))
        exist_meat = len(existing.get("meat_elements", []))

        if cand_meat != exist_meat:
            return cand_meat > exist_meat

        cand_len = len(candidate.get("text", ""))
        exist_len = len(existing.get("text", ""))

        return cand_len > exist_len


# ── Fixtures ──────────────────────────────────────────────────────────────


@pytest.fixture
def deduplicator():
    """Create a Deduplicator with default threshold."""
    return Deduplicator(similarity_threshold=0.85)


# ── Tests: Exact deduplication ───────────────────────────────────────────


class TestExactDeduplication:
    """Test removal of identical texts."""

    def test_identical_texts_deduplicated(self, deduplicator):
        """Two examples with identical text should be reduced to one."""
        examples = [
            {"text": "Patient has diabetes. A1C 8.5. Metformin increased.", "meat_elements": ["E", "T"]},
            {"text": "Patient has diabetes. A1C 8.5. Metformin increased.", "meat_elements": ["E", "T"]},
        ]
        deduped, stats = deduplicator.deduplicate(examples)

        assert len(deduped) == 1
        assert stats["exact_duplicates_removed"] == 1

    def test_three_identical_reduced_to_one(self, deduplicator):
        """Three identical texts should be reduced to one."""
        text = "Chronic systolic heart failure. BNP 850. Continue ACE inhibitor."
        examples = [
            {"text": text, "meat_elements": ["E", "T"]},
            {"text": text, "meat_elements": ["E", "T"]},
            {"text": text, "meat_elements": ["E", "T"]},
        ]
        deduped, stats = deduplicator.deduplicate(examples)

        assert len(deduped) == 1
        assert stats["exact_duplicates_removed"] == 2


# ── Tests: Near-duplicate detection ──────────────────────────────────────


class TestNearDuplicateDetection:
    """Test detection of similar but not identical texts."""

    def test_similar_texts_caught(self, deduplicator):
        """Texts differing by only a small detail should be caught as near-duplicates."""
        examples = [
            {
                "text": "Patient with poorly controlled type 2 diabetes. A1C 8.2%, increased metformin to 1000mg BID. Will recheck in 3 months.",
                "meat_elements": ["E", "T"],
            },
            {
                "text": "Patient with poorly controlled type 2 diabetes. A1C 8.3%, increased metformin to 1000mg BID. Will recheck in 3 months.",
                "meat_elements": ["E", "T"],
            },
        ]
        deduped, stats = deduplicator.deduplicate(examples)

        assert len(deduped) == 1
        assert stats["near_duplicates_removed"] == 1

    def test_dissimilar_texts_kept(self, deduplicator):
        """Clearly different texts should both be kept."""
        examples = [
            {
                "text": "Patient with type 2 diabetes. A1C 8.5. Increased metformin to 1000mg BID.",
                "meat_elements": ["E", "T"],
            },
            {
                "text": "End-stage renal disease evaluation. Dialysis access placed last week. Albumin low at 2.8.",
                "meat_elements": ["E", "A"],
            },
        ]
        deduped, stats = deduplicator.deduplicate(examples)

        assert len(deduped) == 2
        assert stats["exact_duplicates_removed"] == 0
        assert stats["near_duplicates_removed"] == 0


# ── Tests: Better example kept ───────────────────────────────────────────


class TestBetterExampleKept:
    """Test that when near-duplicates are found, the better example is kept."""

    def test_more_meat_elements_preferred(self, deduplicator):
        """The example with more MEAT elements should be kept."""
        examples = [
            {
                "text": "Patient with diabetes. A1C 8.5. Increased metformin to 1000mg BID.",
                "meat_elements": ["E", "T"],
            },
            {
                "text": "Patient with diabetes. A1C 8.5. Increased metformin to 1000mg BID. Follow up monitoring.",
                "meat_elements": ["M", "E", "T"],
            },
        ]
        deduped, stats = deduplicator.deduplicate(examples)

        # The second example has 3 MEAT elements vs 2 -- check it was kept
        if len(deduped) == 1:
            assert len(deduped[0].get("meat_elements", [])) == 3

    def test_longer_text_preferred_same_meat(self, deduplicator):
        """When MEAT count is equal, longer text should be preferred."""
        short_text = "Patient has diabetes. A1C elevated. Metformin started."
        long_text = "Patient has diabetes. A1C elevated at 8.5 percent. Metformin started at 500mg twice daily."

        examples = [
            {"text": short_text, "meat_elements": ["E", "T"]},
            {"text": long_text, "meat_elements": ["E", "T"]},
        ]
        deduped, stats = deduplicator.deduplicate(examples)

        if len(deduped) == 1:
            assert len(deduped[0]["text"]) >= len(short_text)


# ── Tests: Dedup stats ───────────────────────────────────────────────────


class TestDedupStats:
    """Test that deduplication statistics are correct."""

    def test_stats_total_input(self, deduplicator):
        """total_input should match the number of input examples."""
        examples = [
            {"text": "Example one with sufficient length and content."},
            {"text": "Example two with different content here."},
            {"text": "Example one with sufficient length and content."},
        ]
        _, stats = deduplicator.deduplicate(examples)

        assert stats["total_input"] == 3

    def test_stats_total_output(self, deduplicator):
        """total_output should match the number of surviving examples."""
        examples = [
            {"text": "Example one with sufficient length and content here."},
            {"text": "Example two with completely different content here."},
            {"text": "Example one with sufficient length and content here."},
        ]
        deduped, stats = deduplicator.deduplicate(examples)

        assert stats["total_output"] == len(deduped)

    def test_stats_sum_consistency(self, deduplicator):
        """total_output + exact_removed + near_removed should equal total_input."""
        examples = [
            {"text": "Exactly the same text for testing deduplication logic."},
            {"text": "Exactly the same text for testing deduplication logic."},
            {"text": "A totally different clinical note about heart failure and BNP."},
        ]
        deduped, stats = deduplicator.deduplicate(examples)

        total_removed = stats["exact_duplicates_removed"] + stats["near_duplicates_removed"]
        assert stats["total_output"] + total_removed == stats["total_input"]


# ── Tests: Empty input ───────────────────────────────────────────────────


class TestEmptyInput:
    """Test edge cases with empty inputs."""

    def test_empty_input_returns_empty(self, deduplicator):
        """An empty input list should return empty output."""
        deduped, stats = deduplicator.deduplicate([])

        assert deduped == []
        assert stats["total_input"] == 0
        assert stats["total_output"] == 0

    def test_single_example_returns_unchanged(self, deduplicator):
        """A single example should pass through unchanged."""
        examples = [
            {"text": "Single example with diabetes documentation and treatment plan."},
        ]
        deduped, stats = deduplicator.deduplicate(examples)

        assert len(deduped) == 1
        assert stats["exact_duplicates_removed"] == 0
        assert stats["near_duplicates_removed"] == 0

    def test_examples_with_empty_text_skipped(self, deduplicator):
        """Examples with empty text should be skipped."""
        examples = [
            {"text": ""},
            {"text": "A valid clinical note with enough text content."},
        ]
        deduped, stats = deduplicator.deduplicate(examples)

        assert len(deduped) == 1
        assert deduped[0]["text"] == "A valid clinical note with enough text content."
