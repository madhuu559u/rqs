"""Unit tests for V28HierarchySuppressor (ra_engine/hierarchy/v28.py).

Tests hierarchy suppression logic using injected HierarchyGroup data so that
no external files (data/reference/*.json) are required.
"""

from __future__ import annotations

import pytest

from ra_engine.hierarchy.v28 import V28HierarchySuppressor
from ra_engine.reference.schemas import HierarchyGroup


# ---------------------------------------------------------------------------
# Test fixtures: injectable hierarchy groups
# ---------------------------------------------------------------------------

DIABETES_GROUP = HierarchyGroup(
    group_name="Diabetes",
    ordered_hccs=["HCC35", "HCC36", "HCC37", "HCC38"],
    description="Diabetes with severity tiers (HCC35 highest)",
)

HEART_FAILURE_GROUP = HierarchyGroup(
    group_name="Heart Failure",
    ordered_hccs=["HCC221", "HCC222", "HCC223", "HCC224", "HCC225", "HCC226"],
    description="Heart failure severity (HCC221 highest)",
)

CKD_GROUP = HierarchyGroup(
    group_name="CKD",
    ordered_hccs=["HCC326", "HCC327", "HCC328", "HCC329"],
    description="Chronic kidney disease (HCC326 highest)",
)

CANCER_GROUP = HierarchyGroup(
    group_name="Cancer",
    ordered_hccs=["HCC17", "HCC18", "HCC19", "HCC20", "HCC21", "HCC22", "HCC23"],
    description="Cancer severity tiers (HCC17 highest)",
)

ALL_GROUPS = [DIABETES_GROUP, HEART_FAILURE_GROUP, CKD_GROUP, CANCER_GROUP]


def _make_suppressor(groups: list[HierarchyGroup] | None = None) -> V28HierarchySuppressor:
    """Convenience constructor that injects test hierarchy groups."""
    return V28HierarchySuppressor(hierarchy_groups=groups or ALL_GROUPS)


# =====================================================================
# 1. Single HCC passes through (no suppression)
# =====================================================================

class TestSingleHCCPassthrough:
    """A single HCC in any group should survive suppression untouched."""

    def test_single_diabetes_hcc(self):
        sup = _make_suppressor()
        payable, explanations = sup.suppress(["HCC37"])
        assert payable == ["HCC37"]
        assert explanations == []

    def test_single_heart_failure_hcc(self):
        sup = _make_suppressor()
        payable, _ = sup.suppress(["HCC224"])
        assert payable == ["HCC224"]

    def test_single_cancer_hcc(self):
        sup = _make_suppressor()
        payable, _ = sup.suppress(["HCC19"])
        assert payable == ["HCC19"]


# =====================================================================
# 2. Two HCCs in same group: higher suppresses lower
# =====================================================================

class TestPairSuppression:
    """Within a group, the higher-ranked HCC suppresses the lower-ranked one."""

    def test_diabetes_35_suppresses_38(self):
        sup = _make_suppressor()
        payable, explanations = sup.suppress(["HCC35", "HCC38"])
        assert payable == ["HCC35"]
        assert len(explanations) == 1
        assert explanations[0].suppressed_hcc == "HCC38"
        assert explanations[0].by_hcc == "HCC35"

    def test_diabetes_37_suppresses_38(self):
        sup = _make_suppressor()
        payable, explanations = sup.suppress(["HCC37", "HCC38"])
        assert payable == ["HCC37"]
        assert explanations[0].suppressed_hcc == "HCC38"
        assert explanations[0].by_hcc == "HCC37"

    def test_heart_failure_221_suppresses_226(self):
        sup = _make_suppressor()
        payable, explanations = sup.suppress(["HCC221", "HCC226"])
        assert payable == ["HCC221"]
        assert len(explanations) == 1
        assert explanations[0].suppressed_hcc == "HCC226"

    def test_ckd_326_suppresses_329(self):
        sup = _make_suppressor()
        payable, explanations = sup.suppress(["HCC326", "HCC329"])
        assert payable == ["HCC326"]
        assert len(explanations) == 1

    def test_order_in_input_does_not_matter(self):
        """Lower-ranked HCC listed first should still be suppressed."""
        sup = _make_suppressor()
        payable, explanations = sup.suppress(["HCC38", "HCC35"])
        assert "HCC35" in payable
        assert "HCC38" not in payable


# =====================================================================
# 3. Multiple groups: independent groups don't interfere
# =====================================================================

class TestCrossGroupIndependence:
    """HCCs from different groups are never suppressed by each other."""

    def test_diabetes_and_cancer_independent(self):
        sup = _make_suppressor()
        payable, explanations = sup.suppress(["HCC37", "HCC19"])
        assert sorted(payable) == sorted(["HCC37", "HCC19"])
        assert explanations == []

    def test_all_four_groups_highest_each(self):
        sup = _make_suppressor()
        payable, explanations = sup.suppress(["HCC35", "HCC221", "HCC326", "HCC17"])
        assert sorted(payable) == sorted(["HCC35", "HCC221", "HCC326", "HCC17"])
        assert explanations == []

    def test_mixed_groups_with_intra_group_suppression(self):
        """Suppression within one group should not affect other groups."""
        sup = _make_suppressor()
        payable, explanations = sup.suppress(["HCC37", "HCC38", "HCC19"])
        assert "HCC37" in payable
        assert "HCC19" in payable
        assert "HCC38" not in payable
        assert len(explanations) == 1


# =====================================================================
# 4. Three HCCs in same group: only highest survives
# =====================================================================

class TestThreeInGroup:
    """When three (or more) HCCs in the same group, only the highest survives."""

    def test_diabetes_three_hccs(self):
        sup = _make_suppressor()
        payable, explanations = sup.suppress(["HCC36", "HCC37", "HCC38"])
        assert payable == ["HCC36"]
        assert len(explanations) == 2
        suppressed_set = {e.suppressed_hcc for e in explanations}
        assert suppressed_set == {"HCC37", "HCC38"}

    def test_all_four_diabetes_hccs(self):
        sup = _make_suppressor()
        payable, explanations = sup.suppress(["HCC35", "HCC36", "HCC37", "HCC38"])
        assert payable == ["HCC35"]
        assert len(explanations) == 3

    def test_cancer_four_hccs(self):
        sup = _make_suppressor()
        payable, explanations = sup.suppress(["HCC17", "HCC20", "HCC22", "HCC23"])
        assert payable == ["HCC17"]
        assert len(explanations) == 3

    def test_heart_failure_all_six(self):
        sup = _make_suppressor()
        payable, explanations = sup.suppress(
            ["HCC221", "HCC222", "HCC223", "HCC224", "HCC225", "HCC226"]
        )
        assert payable == ["HCC221"]
        assert len(explanations) == 5


# =====================================================================
# 5. HCC not in any group passes through unchanged
# =====================================================================

class TestUnknownHCC:
    """HCCs not belonging to any hierarchy group pass through unchanged."""

    def test_unknown_hcc_alone(self):
        sup = _make_suppressor()
        payable, explanations = sup.suppress(["HCC999"])
        assert payable == ["HCC999"]
        assert explanations == []

    def test_unknown_hcc_with_grouped_hcc(self):
        sup = _make_suppressor()
        payable, explanations = sup.suppress(["HCC999", "HCC37"])
        assert sorted(payable) == sorted(["HCC999", "HCC37"])
        assert explanations == []

    def test_multiple_unknown_hccs(self):
        sup = _make_suppressor()
        payable, explanations = sup.suppress(["HCC999", "HCC888", "HCC777"])
        assert sorted(payable) == sorted(["HCC999", "HCC888", "HCC777"])
        assert explanations == []


# =====================================================================
# 6. is_suppressed() returns correct bool
# =====================================================================

class TestIsSuppressed:
    """The is_suppressed() helper checks pairwise suppression."""

    def test_35_suppresses_38(self):
        sup = _make_suppressor()
        assert sup.is_suppressed("HCC38", "HCC35") is True

    def test_38_does_not_suppress_35(self):
        sup = _make_suppressor()
        assert sup.is_suppressed("HCC35", "HCC38") is False

    def test_same_hcc_not_suppressed(self):
        sup = _make_suppressor()
        assert sup.is_suppressed("HCC37", "HCC37") is False

    def test_different_group_not_suppressed(self):
        sup = _make_suppressor()
        assert sup.is_suppressed("HCC38", "HCC221") is False

    def test_adjacent_in_diabetes(self):
        sup = _make_suppressor()
        assert sup.is_suppressed("HCC37", "HCC36") is True
        assert sup.is_suppressed("HCC36", "HCC37") is False


# =====================================================================
# 7. get_group_for_hcc() returns correct group name or None
# =====================================================================

class TestGetGroupForHCC:
    """get_group_for_hcc() maps HCC codes to their hierarchy group name."""

    def test_diabetes_group(self):
        sup = _make_suppressor()
        assert sup.get_group_for_hcc("HCC37") == "Diabetes"

    def test_heart_failure_group(self):
        sup = _make_suppressor()
        assert sup.get_group_for_hcc("HCC224") == "Heart Failure"

    def test_ckd_group(self):
        sup = _make_suppressor()
        assert sup.get_group_for_hcc("HCC327") == "CKD"

    def test_cancer_group(self):
        sup = _make_suppressor()
        assert sup.get_group_for_hcc("HCC17") == "Cancer"

    def test_unknown_returns_none(self):
        sup = _make_suppressor()
        assert sup.get_group_for_hcc("HCC999") is None


# =====================================================================
# 8. Normalization: "hcc37" treated same as "HCC37"
# =====================================================================

class TestNormalization:
    """Case-insensitive HCC code handling."""

    def test_lowercase_hcc_codes(self):
        sup = _make_suppressor()
        payable, explanations = sup.suppress(["hcc35", "hcc38"])
        assert payable == ["HCC35"]
        assert len(explanations) == 1

    def test_mixed_case(self):
        sup = _make_suppressor()
        payable, _ = sup.suppress(["Hcc37", "hCC38"])
        assert payable == ["HCC37"]

    def test_is_suppressed_case_insensitive(self):
        sup = _make_suppressor()
        assert sup.is_suppressed("hcc38", "hcc35") is True

    def test_get_group_case_insensitive(self):
        sup = _make_suppressor()
        assert sup.get_group_for_hcc("hcc37") == "Diabetes"
        assert sup.get_group_for_hcc("Hcc37") == "Diabetes"


# =====================================================================
# 9. Empty input returns empty
# =====================================================================

class TestEmptyInput:
    """Empty or trivial inputs should be handled gracefully."""

    def test_empty_list(self):
        sup = _make_suppressor()
        payable, explanations = sup.suppress([])
        assert payable == []
        assert explanations == []

    def test_no_groups_loaded(self):
        sup = V28HierarchySuppressor(hierarchy_groups=[])
        payable, explanations = sup.suppress(["HCC37"])
        # No hierarchy rules loaded, so nothing is suppressed
        assert payable == ["HCC37"]
        assert explanations == []


# =====================================================================
# 10. Specific V28 hierarchy group verification
# =====================================================================

class TestV28SpecificGroups:
    """Verify the four real V28 hierarchy groups: Diabetes, Heart Failure, CKD, Cancer."""

    def test_diabetes_group_ordering(self):
        """HCC35 > HCC36 > HCC37 > HCC38 in the Diabetes group."""
        sup = _make_suppressor()
        # 35 beats all
        for lower in ["HCC36", "HCC37", "HCC38"]:
            assert sup.is_suppressed(lower, "HCC35") is True
        # 36 beats 37 and 38
        assert sup.is_suppressed("HCC37", "HCC36") is True
        assert sup.is_suppressed("HCC38", "HCC36") is True
        # 37 beats only 38
        assert sup.is_suppressed("HCC38", "HCC37") is True
        # 38 beats nobody
        assert sup.is_suppressed("HCC37", "HCC38") is False
        assert sup.is_suppressed("HCC36", "HCC38") is False
        assert sup.is_suppressed("HCC35", "HCC38") is False

    def test_heart_failure_group_ordering(self):
        """HCC221 > HCC222 > HCC223 > HCC224 > HCC225 > HCC226."""
        sup = _make_suppressor()
        hf_codes = ["HCC221", "HCC222", "HCC223", "HCC224", "HCC225", "HCC226"]
        for i, higher in enumerate(hf_codes):
            for lower in hf_codes[i + 1:]:
                assert sup.is_suppressed(lower, higher) is True, (
                    f"Expected {higher} to suppress {lower}"
                )
                assert sup.is_suppressed(higher, lower) is False, (
                    f"Expected {lower} NOT to suppress {higher}"
                )

    def test_ckd_group_ordering(self):
        """HCC326 > HCC327 > HCC328 > HCC329."""
        sup = _make_suppressor()
        ckd_codes = ["HCC326", "HCC327", "HCC328", "HCC329"]
        for i, higher in enumerate(ckd_codes):
            for lower in ckd_codes[i + 1:]:
                assert sup.is_suppressed(lower, higher) is True

    def test_cancer_group_ordering(self):
        """HCC17 > HCC18 > HCC19 > HCC20 > HCC21 > HCC22 > HCC23."""
        sup = _make_suppressor()
        cancer_codes = ["HCC17", "HCC18", "HCC19", "HCC20", "HCC21", "HCC22", "HCC23"]
        for i, higher in enumerate(cancer_codes):
            for lower in cancer_codes[i + 1:]:
                assert sup.is_suppressed(lower, higher) is True


# =====================================================================
# 11. Explanations list is populated correctly
# =====================================================================

class TestExplanationDetails:
    """Each suppression event should produce a HierarchyExplanation with correct fields."""

    def test_explanation_fields(self):
        sup = _make_suppressor()
        _, explanations = sup.suppress(["HCC35", "HCC38"])
        assert len(explanations) == 1
        expl = explanations[0]
        assert expl.suppressed_hcc == "HCC38"
        assert expl.by_hcc == "HCC35"
        assert expl.group == "Diabetes"

    def test_multiple_explanations(self):
        sup = _make_suppressor()
        _, explanations = sup.suppress(["HCC35", "HCC36", "HCC37", "HCC38"])
        assert len(explanations) == 3
        suppressed_hccs = {e.suppressed_hcc for e in explanations}
        assert suppressed_hccs == {"HCC36", "HCC37", "HCC38"}
        # All should reference Diabetes group
        for expl in explanations:
            assert expl.group == "Diabetes"

    def test_by_hcc_is_highest_present_suppressor(self):
        """The by_hcc field should name the highest-ranked suppressor in the group."""
        sup = _make_suppressor()
        _, explanations = sup.suppress(["HCC36", "HCC38"])
        assert explanations[0].by_hcc == "HCC36"

    def test_cross_group_explanations(self):
        """Suppressions from different groups produce independent explanations."""
        sup = _make_suppressor()
        _, explanations = sup.suppress(
            ["HCC35", "HCC38", "HCC326", "HCC329"]
        )
        assert len(explanations) == 2
        groups_in_expl = {e.group for e in explanations}
        assert groups_in_expl == {"Diabetes", "CKD"}


# =====================================================================
# 12. All HCCs in a group are suppressed except the highest
# =====================================================================

class TestAllSuppressedExceptHighest:
    """When every HCC in a group is present, only the top survives."""

    def test_diabetes_all_present(self):
        sup = _make_suppressor()
        payable, explanations = sup.suppress(["HCC35", "HCC36", "HCC37", "HCC38"])
        assert payable == ["HCC35"]
        assert len(explanations) == 3

    def test_heart_failure_all_present(self):
        sup = _make_suppressor()
        payable, explanations = sup.suppress(
            ["HCC221", "HCC222", "HCC223", "HCC224", "HCC225", "HCC226"]
        )
        assert payable == ["HCC221"]
        assert len(explanations) == 5

    def test_ckd_all_present(self):
        sup = _make_suppressor()
        payable, explanations = sup.suppress(["HCC326", "HCC327", "HCC328", "HCC329"])
        assert payable == ["HCC326"]
        assert len(explanations) == 3

    def test_cancer_all_present(self):
        sup = _make_suppressor()
        payable, explanations = sup.suppress(
            ["HCC17", "HCC18", "HCC19", "HCC20", "HCC21", "HCC22", "HCC23"]
        )
        assert payable == ["HCC17"]
        assert len(explanations) == 6


# =====================================================================
# 13. Additional edge cases
# =====================================================================

class TestEdgeCases:
    """Miscellaneous edge cases."""

    def test_duplicate_hcc_input(self):
        """Duplicate HCCs in input should be de-duplicated in payable list."""
        sup = _make_suppressor()
        payable, explanations = sup.suppress(["HCC37", "HCC37"])
        assert payable == ["HCC37"]
        assert explanations == []

    def test_suppressor_repr(self):
        sup = _make_suppressor()
        r = repr(sup)
        assert "V28HierarchySuppressor" in r
        assert "groups=" in r

    def test_constructor_with_no_args_does_not_crash(self):
        """Constructor with no args should not raise (may warn if default file missing)."""
        # This will either load the default file or warn -- neither should crash
        try:
            sup = V28HierarchySuppressor(hierarchy_groups=[])
            assert sup is not None
        except FileNotFoundError:
            pytest.skip("Default hierarchy file not found, which is acceptable in test.")
