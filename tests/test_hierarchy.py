"""Tests for CMS-HCC V28 hierarchy suppression logic.

Tests the three core functions from apply_v28_hierarchy:
  - apply_hierarchy:          Returns final payable HCC set after suppression.
  - get_suppressed_hccs:      Returns audit trail of suppressions.
  - get_hierarchy_violations: Detects hierarchy violations in prediction sets.

All tests use an in-memory fixture hierarchy dict -- no external files required.
"""

import pytest

from hcc_bench_v28.apply_v28_hierarchy import (
    apply_hierarchy,
    get_suppressed_hccs,
    get_hierarchy_violations,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_hierarchy():
    """In-memory hierarchy dict covering four independent groups."""
    return {
        "groups": {
            "Diabetes": {
                "ordered_hccs": ["HCC37", "HCC38"],
                "description": "HCC37 suppresses HCC38",
            },
            "Cancer": {
                "ordered_hccs": ["HCC8", "HCC9", "HCC10", "HCC11", "HCC12"],
                "description": "HCC8 is highest severity in cancer group",
            },
            "Heart_Failure": {
                "ordered_hccs": ["HCC221", "HCC222", "HCC223", "HCC224"],
                "description": "Heart failure severity hierarchy",
            },
            "Kidney": {
                "ordered_hccs": ["HCC326", "HCC327", "HCC328"],
                "description": "Kidney disease severity hierarchy",
            },
        }
    }


# ===================================================================
# Tests: apply_hierarchy
# ===================================================================

class TestApplyHierarchySingleHCC:
    """When only one HCC from a group is present, no suppression occurs."""

    def test_single_hcc_no_suppression(self, sample_hierarchy):
        result = apply_hierarchy({"HCC37"}, sample_hierarchy)
        assert result == {"HCC37"}

    def test_single_hcc_from_middle_of_group(self, sample_hierarchy):
        """A mid-ranked HCC alone should pass through unchanged."""
        result = apply_hierarchy({"HCC10"}, sample_hierarchy)
        assert result == {"HCC10"}

    def test_single_hcc_lowest_in_group(self, sample_hierarchy):
        """The lowest-ranked HCC alone should still survive."""
        result = apply_hierarchy({"HCC224"}, sample_hierarchy)
        assert result == {"HCC224"}


class TestApplyHierarchySameGroup:
    """Two or more HCCs in the same group -- keep only the highest-ranked."""

    def test_two_hccs_same_group_keeps_higher(self, sample_hierarchy):
        """HCC37 and HCC38 in Diabetes group -- HCC37 survives."""
        result = apply_hierarchy({"HCC37", "HCC38"}, sample_hierarchy)
        assert result == {"HCC37"}

    def test_three_hccs_same_group_keeps_highest(self, sample_hierarchy):
        """Heart failure group with HCC222, HCC223, HCC224 -- HCC222 survives."""
        result = apply_hierarchy({"HCC222", "HCC223", "HCC224"}, sample_hierarchy)
        assert result == {"HCC222"}

    def test_all_five_cancer_hccs_keeps_top(self, sample_hierarchy):
        """All five cancer HCCs present -- only HCC8 survives."""
        full_set = {"HCC8", "HCC9", "HCC10", "HCC11", "HCC12"}
        result = apply_hierarchy(full_set, sample_hierarchy)
        assert result == {"HCC8"}

    def test_non_adjacent_pair_in_group(self, sample_hierarchy):
        """HCC8 and HCC12 (first and last in Cancer group) -- HCC8 survives."""
        result = apply_hierarchy({"HCC8", "HCC12"}, sample_hierarchy)
        assert result == {"HCC8"}

    def test_middle_pair_without_top(self, sample_hierarchy):
        """HCC10 and HCC12 (mid/low in cancer) -- HCC10 survives."""
        result = apply_hierarchy({"HCC10", "HCC12"}, sample_hierarchy)
        assert result == {"HCC10"}


class TestApplyHierarchyMultipleGroups:
    """Suppression applies independently across groups."""

    def test_independent_groups_both_suppressed(self, sample_hierarchy):
        """HCC37+HCC38 (Diabetes) AND HCC221+HCC224 (HF) -- one survivor per group."""
        hcc_set = {"HCC37", "HCC38", "HCC221", "HCC224"}
        result = apply_hierarchy(hcc_set, sample_hierarchy)
        assert result == {"HCC37", "HCC221"}

    def test_three_groups_each_with_pair(self, sample_hierarchy):
        """Pairs in three different groups -- one survivor from each."""
        hcc_set = {"HCC37", "HCC38", "HCC8", "HCC12", "HCC326", "HCC328"}
        result = apply_hierarchy(hcc_set, sample_hierarchy)
        assert result == {"HCC37", "HCC8", "HCC326"}

    def test_mixed_suppression_and_passthrough(self, sample_hierarchy):
        """One group gets suppressed, another has a single code (passthrough)."""
        hcc_set = {"HCC37", "HCC38", "HCC221"}
        result = apply_hierarchy(hcc_set, sample_hierarchy)
        assert result == {"HCC37", "HCC221"}


class TestApplyHierarchyDifferentGroups:
    """HCCs from different groups should not interact."""

    def test_one_per_group_all_survive(self, sample_hierarchy):
        """One HCC per group -- all survive."""
        hcc_set = {"HCC37", "HCC8", "HCC221", "HCC326"}
        result = apply_hierarchy(hcc_set, sample_hierarchy)
        assert result == hcc_set

    def test_non_hierarchy_with_hierarchy_codes(self, sample_hierarchy):
        """Mixing non-hierarchy HCC codes with hierarchy codes."""
        hcc_set = {"HCC37", "HCC38", "HCC92", "HCC100"}
        result = apply_hierarchy(hcc_set, sample_hierarchy)
        # HCC38 suppressed by HCC37; HCC92 and HCC100 pass through
        assert result == {"HCC37", "HCC92", "HCC100"}


class TestApplyHierarchyEdgeCases:
    """Edge cases: empty input, unknown codes."""

    def test_empty_input_returns_empty(self, sample_hierarchy):
        result = apply_hierarchy(set(), sample_hierarchy)
        assert result == set()

    def test_unknown_hcc_codes_pass_through(self, sample_hierarchy):
        """HCC codes not in any hierarchy group pass through unchanged."""
        hcc_set = {"HCC999", "HCC888", "HCC777"}
        result = apply_hierarchy(hcc_set, sample_hierarchy)
        assert result == hcc_set

    def test_unknown_mixed_with_known(self, sample_hierarchy):
        """Unknown codes alongside a hierarchy pair -- unknowns pass through."""
        hcc_set = {"HCC37", "HCC38", "HCC999"}
        result = apply_hierarchy(hcc_set, sample_hierarchy)
        assert result == {"HCC37", "HCC999"}

    def test_returns_new_set_not_mutating_input(self, sample_hierarchy):
        """apply_hierarchy should not mutate the input set."""
        original = {"HCC37", "HCC38"}
        original_copy = set(original)
        _ = apply_hierarchy(original, sample_hierarchy)
        assert original == original_copy


# ===================================================================
# Tests: get_suppressed_hccs
# ===================================================================

class TestGetSuppressedHCCs:
    """Tests for the audit-trail function."""

    def test_no_suppression_returns_empty_dict(self, sample_hierarchy):
        result = get_suppressed_hccs({"HCC37"}, sample_hierarchy)
        assert result == {}

    def test_empty_input_returns_empty_dict(self, sample_hierarchy):
        result = get_suppressed_hccs(set(), sample_hierarchy)
        assert result == {}

    def test_single_suppression_pair(self, sample_hierarchy):
        """HCC37 suppresses HCC38 -- audit trail shows HCC38 -> HCC37."""
        result = get_suppressed_hccs({"HCC37", "HCC38"}, sample_hierarchy)
        assert result == {"HCC38": "HCC37"}

    def test_multiple_suppressions_in_one_group(self, sample_hierarchy):
        """HCC8 suppresses HCC9, HCC10, HCC11, HCC12."""
        hcc_set = {"HCC8", "HCC9", "HCC10", "HCC11", "HCC12"}
        result = get_suppressed_hccs(hcc_set, sample_hierarchy)
        assert result == {
            "HCC9": "HCC8",
            "HCC10": "HCC8",
            "HCC11": "HCC8",
            "HCC12": "HCC8",
        }

    def test_multi_group_audit_trail(self, sample_hierarchy):
        """Suppressions across multiple groups each produce audit entries."""
        hcc_set = {"HCC37", "HCC38", "HCC221", "HCC224"}
        result = get_suppressed_hccs(hcc_set, sample_hierarchy)
        assert "HCC38" in result
        assert result["HCC38"] == "HCC37"
        assert "HCC224" in result
        assert result["HCC224"] == "HCC221"
        assert len(result) == 2

    def test_suppression_map_excludes_keepers(self, sample_hierarchy):
        """Keeper HCCs should never appear as keys in the suppression map."""
        hcc_set = {"HCC8", "HCC10", "HCC12"}
        result = get_suppressed_hccs(hcc_set, sample_hierarchy)
        assert "HCC8" not in result
        assert "HCC10" in result  # suppressed by HCC8
        assert "HCC12" in result  # suppressed by HCC8

    def test_unknown_codes_produce_no_suppressions(self, sample_hierarchy):
        result = get_suppressed_hccs({"HCC999", "HCC888"}, sample_hierarchy)
        assert result == {}


# ===================================================================
# Tests: get_hierarchy_violations
# ===================================================================

class TestGetHierarchyViolations:
    """Tests for the violation-detection function."""

    def test_no_violations_returns_empty_list(self, sample_hierarchy):
        """A prediction with one HCC per group should have no violations."""
        result = get_hierarchy_violations({"HCC37", "HCC8"}, sample_hierarchy)
        assert result == []

    def test_empty_prediction_no_violations(self, sample_hierarchy):
        result = get_hierarchy_violations(set(), sample_hierarchy)
        assert result == []

    def test_single_violation_detected(self, sample_hierarchy):
        """HCC37 and HCC38 together is a violation in the Diabetes group."""
        result = get_hierarchy_violations({"HCC37", "HCC38"}, sample_hierarchy)
        assert len(result) == 1
        violation = result[0]
        assert violation["group"] == "Diabetes"
        assert violation["keeper"] == "HCC37"
        assert "HCC38" in violation["violations"]
        assert "HCC37" in violation["present"]
        assert "HCC38" in violation["present"]

    def test_multiple_violations_in_same_group(self, sample_hierarchy):
        """Multiple co-occurring HCCs in one group produce a single violation."""
        pred = {"HCC8", "HCC9", "HCC10"}
        result = get_hierarchy_violations(pred, sample_hierarchy)
        assert len(result) == 1
        assert result[0]["keeper"] == "HCC8"
        assert set(result[0]["violations"]) == {"HCC9", "HCC10"}

    def test_violations_across_groups(self, sample_hierarchy):
        """Violations in two different groups produce two violation entries."""
        pred = {"HCC37", "HCC38", "HCC221", "HCC224"}
        result = get_hierarchy_violations(pred, sample_hierarchy)
        assert len(result) == 2
        groups = {v["group"] for v in result}
        assert "Diabetes" in groups
        assert "Heart_Failure" in groups

    def test_non_hierarchy_codes_no_violations(self, sample_hierarchy):
        """Non-hierarchy codes never trigger violations."""
        result = get_hierarchy_violations({"HCC999", "HCC888"}, sample_hierarchy)
        assert result == []

    def test_violation_contains_correct_present_list(self, sample_hierarchy):
        """The 'present' field should list HCCs in hierarchy order."""
        pred = {"HCC10", "HCC12", "HCC8"}
        result = get_hierarchy_violations(pred, sample_hierarchy)
        assert len(result) == 1
        # present should be ordered by hierarchy (HCC8, HCC10, HCC12)
        assert result[0]["present"] == ["HCC8", "HCC10", "HCC12"]

    def test_post_suppression_has_no_violations(self, sample_hierarchy):
        """After applying hierarchy, the result should have zero violations."""
        raw = {"HCC37", "HCC38", "HCC8", "HCC12"}
        final = apply_hierarchy(raw, sample_hierarchy)
        violations = get_hierarchy_violations(final, sample_hierarchy)
        assert violations == []
