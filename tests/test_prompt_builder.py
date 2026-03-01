"""Tests for prompt building logic.

The prompt builder module does not yet exist as a file, so these tests
define the expected interface and behaviour for when it is implemented.
Tests are written against a mock/stub PromptBuilder to validate:
  - Prompts include the correct ICD code and description
  - Prompts include MEAT requirements
  - Prompts include comorbidity instructions when provided
  - Negative prompts include dropped V28 codes
  - Style distribution sums to the batch size
  - Prompts request JSON output format

Since the prompt_builder module does not exist yet, tests construct the
expected prompt content inline and verify the contract that a future
PromptBuilder must satisfy.
"""

import json
from unittest.mock import MagicMock

import pytest


# ── Stub PromptBuilder for interface testing ─────────────────────────────


class PromptBuilder:
    """Stub prompt builder implementing the expected interface.

    This stub will be replaced by the real implementation once
    ``src/synthetic/prompt_builder.py`` is created.  Tests validate
    the contract this class must fulfil.
    """

    def __init__(self, label_space: dict, config: dict):
        self._label_space = label_space
        self._config = config
        self._style_distribution = config.get("synthetic", {}).get(
            "style_distribution", {}
        )

    def build_positive_prompt(
        self,
        icd10_code: str,
        hcc_code: str,
        batch_size: int = 10,
        comorbid_codes: list[str] | None = None,
    ) -> str:
        """Build a prompt for generating positive training examples."""
        code_info = self._label_space.get("codes", {}).get(icd10_code, {})
        description = code_info.get("description", "Unknown")

        # Calculate style counts from distribution
        style_counts = self._compute_style_counts(batch_size)

        prompt_parts = [
            f"Generate {batch_size} clinical note snippets for ICD-10-CM code {icd10_code}",
            f"({description})",
            f"mapping to {hcc_code}.",
            "",
            "MEAT Documentation Requirements:",
            "Each note MUST contain at least 2 of the following MEAT elements:",
            "- M (Monitoring): Vitals, symptoms tracking, follow-up",
            "- E (Evaluating): Lab results, test findings, imaging",
            "- A (Assessing): Clinical assessment, plan, referrals",
            "- T (Treating): Medications, dosage changes, procedures",
            "",
            "Note Style Distribution:",
        ]

        for style, count in style_counts.items():
            prompt_parts.append(f"  - {style}: {count} examples")

        if comorbid_codes:
            prompt_parts.append("")
            prompt_parts.append("Comorbidity Instructions:")
            prompt_parts.append(
                f"Include the following comorbid conditions in some examples: "
                f"{', '.join(comorbid_codes)}"
            )

        prompt_parts.extend([
            "",
            "Output Format:",
            "Return a JSON array of objects, each with keys:",
            '  "text": the clinical note snippet (20-500 characters)',
            '  "meat_elements": list of MEAT element letters present (e.g. ["M", "E", "T"])',
            '  "note_style": one of "assessment", "soap", "discharge", "chart_note"',
            '  "has_comorbidities": boolean',
        ])

        return "\n".join(prompt_parts)

    def build_negative_prompt(
        self,
        icd10_code: str,
        batch_size: int = 5,
        dropped_v28_codes: list[str] | None = None,
    ) -> str:
        """Build a prompt for generating negative training examples."""
        code_info = self._label_space.get("codes", {}).get(icd10_code, {})
        description = code_info.get("description", "Unknown")

        prompt_parts = [
            f"Generate {batch_size} negative clinical note snippets for ICD-10-CM code {icd10_code}",
            f"({description}).",
            "",
            "Negative Example Types:",
            "- ruled_out: Condition was considered but ruled out",
            "- historical: Condition mentioned only in past medical history",
            "- no_meat: Condition listed without any MEAT documentation",
        ]

        if dropped_v28_codes:
            prompt_parts.extend([
                "",
                "V28-Dropped Codes:",
                f"The following codes were dropped in the CMS-HCC V28 transition: "
                f"{', '.join(dropped_v28_codes)}",
                "Include examples showing why these codes no longer qualify.",
            ])

        prompt_parts.extend([
            "",
            "Output Format:",
            "Return a JSON array of objects, each with keys:",
            '  "text": the clinical note snippet (20-500 characters)',
            '  "negative_type": one of "ruled_out", "historical", "no_meat", "dropped_v28"',
        ])

        return "\n".join(prompt_parts)

    def _compute_style_counts(self, batch_size: int) -> dict[str, int]:
        """Compute how many examples per note style for a given batch size."""
        if not self._style_distribution:
            return {"assessment": batch_size}

        counts: dict[str, int] = {}
        allocated = 0
        styles = list(self._style_distribution.items())

        for i, (style, ratio) in enumerate(styles):
            if i == len(styles) - 1:
                # Last style gets the remainder
                counts[style] = batch_size - allocated
            else:
                count = round(batch_size * ratio)
                counts[style] = count
                allocated += count

        return counts


# ── Fixtures ──────────────────────────────────────────────────────────────


@pytest.fixture
def prompt_builder(sample_label_space, sample_config):
    """Create a PromptBuilder with sample data."""
    return PromptBuilder(label_space=sample_label_space, config=sample_config)


# ── Tests: Positive prompt content ───────────────────────────────────────


class TestPositivePromptContent:
    """Test that positive prompts include required elements."""

    def test_prompt_includes_icd_code(self, prompt_builder):
        """The prompt should include the target ICD-10 code."""
        prompt = prompt_builder.build_positive_prompt("E11.65", "HCC 37")
        assert "E11.65" in prompt

    def test_prompt_includes_description(self, prompt_builder):
        """The prompt should include the code's clinical description."""
        prompt = prompt_builder.build_positive_prompt("E11.65", "HCC 37")
        assert "hyperglycemia" in prompt.lower()

    def test_prompt_includes_hcc_code(self, prompt_builder):
        """The prompt should include the target HCC code."""
        prompt = prompt_builder.build_positive_prompt("E11.65", "HCC 37")
        assert "HCC 37" in prompt

    def test_prompt_includes_meat_requirements(self, prompt_builder):
        """The prompt should explain MEAT documentation requirements."""
        prompt = prompt_builder.build_positive_prompt("E11.65", "HCC 37")

        assert "MEAT" in prompt
        assert "Monitoring" in prompt or "M (" in prompt
        assert "Evaluating" in prompt or "E (" in prompt
        assert "Assessing" in prompt or "A (" in prompt
        assert "Treating" in prompt or "T (" in prompt

    def test_prompt_includes_comorbidity_instructions(self, prompt_builder):
        """When comorbid codes are provided, the prompt should include them."""
        prompt = prompt_builder.build_positive_prompt(
            "E11.65",
            "HCC 37",
            comorbid_codes=["N18.4", "I10"],
        )

        assert "N18.4" in prompt
        assert "I10" in prompt
        assert "comorbid" in prompt.lower() or "Comorbidity" in prompt

    def test_prompt_without_comorbidities_omits_section(self, prompt_builder):
        """Without comorbid codes, the comorbidity section should be absent."""
        prompt = prompt_builder.build_positive_prompt("E11.65", "HCC 37")

        assert "Comorbidity Instructions" not in prompt

    def test_prompt_requests_json_format(self, prompt_builder):
        """The prompt should request JSON output."""
        prompt = prompt_builder.build_positive_prompt("E11.65", "HCC 37")

        assert "JSON" in prompt


# ── Tests: Negative prompt content ───────────────────────────────────────


class TestNegativePromptContent:
    """Test that negative prompts include required elements."""

    def test_negative_prompt_includes_icd_code(self, prompt_builder):
        """The negative prompt should reference the ICD-10 code."""
        prompt = prompt_builder.build_negative_prompt("E11.65")
        assert "E11.65" in prompt

    def test_negative_prompt_includes_negative_types(self, prompt_builder):
        """The negative prompt should describe the types of negatives."""
        prompt = prompt_builder.build_negative_prompt("E11.65")

        assert "ruled_out" in prompt
        assert "historical" in prompt or "history" in prompt.lower()
        assert "no_meat" in prompt

    def test_negative_prompt_includes_dropped_v28_codes(self, prompt_builder):
        """When dropped codes are provided, the prompt should reference them."""
        prompt = prompt_builder.build_negative_prompt(
            "E11.65",
            dropped_v28_codes=["Z68.41", "Z68.42"],
        )

        assert "Z68.41" in prompt
        assert "Z68.42" in prompt
        assert "dropped" in prompt.lower() or "V28" in prompt

    def test_negative_prompt_without_dropped_codes(self, prompt_builder):
        """Without dropped codes, the V28-dropped section should be absent."""
        prompt = prompt_builder.build_negative_prompt("E11.65")

        assert "V28-Dropped Codes" not in prompt

    def test_negative_prompt_requests_json_format(self, prompt_builder):
        """The negative prompt should request JSON output."""
        prompt = prompt_builder.build_negative_prompt("E11.65")
        assert "JSON" in prompt


# ── Tests: Style distribution ────────────────────────────────────────────


class TestStyleDistribution:
    """Test that note style counts sum to the batch size."""

    def test_style_counts_sum_to_batch_size(self, prompt_builder):
        """Total style counts should equal the requested batch size."""
        counts = prompt_builder._compute_style_counts(10)
        assert sum(counts.values()) == 10

    def test_style_counts_sum_for_different_batch_sizes(self, prompt_builder):
        """Style distribution should work for various batch sizes."""
        for batch_size in [5, 10, 15, 20, 50, 100]:
            counts = prompt_builder._compute_style_counts(batch_size)
            assert sum(counts.values()) == batch_size, (
                f"Style counts {counts} do not sum to {batch_size}"
            )

    def test_style_distribution_includes_all_styles(self, prompt_builder):
        """All four note styles should appear in the distribution."""
        counts = prompt_builder._compute_style_counts(20)

        expected_styles = {"assessment", "soap", "discharge", "chart_note"}
        assert expected_styles == set(counts.keys())

    def test_style_distribution_proportions_approximate(self, prompt_builder):
        """Style proportions should approximately match the configured ratios."""
        batch_size = 100
        counts = prompt_builder._compute_style_counts(batch_size)

        # assessment: 0.35, soap: 0.30, discharge: 0.20, chart_note: 0.15
        assert abs(counts["assessment"] - 35) <= 2
        assert abs(counts["soap"] - 30) <= 2
        assert abs(counts["discharge"] - 20) <= 2
        assert abs(counts["chart_note"] - 15) <= 2

    def test_style_counts_single_example(self, prompt_builder):
        """A batch size of 1 should still produce valid style counts."""
        counts = prompt_builder._compute_style_counts(1)
        assert sum(counts.values()) == 1

    def test_style_counts_empty_distribution(self, sample_label_space):
        """An empty style distribution should default to all assessment."""
        config_no_styles = {"synthetic": {"style_distribution": {}}}
        builder = PromptBuilder(label_space=sample_label_space, config=config_no_styles)
        counts = builder._compute_style_counts(10)

        assert sum(counts.values()) == 10
