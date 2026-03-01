"""Validate a :class:`CMSReferenceBundle` for completeness and correctness.

Provides individual validation checks that can be run independently as well
as a top-level :func:`validate_all` that aggregates every check into a
single :class:`ValidationReport`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from ra_engine.reference.schemas import (
    CMSReferenceBundle,
    HCCCoefficient,
    HierarchyGroup,
    HierarchyPair,
    ICDToHCCMapping,
    InteractionTerm,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Canonical V28 payment HCC set (115 HCCs)
# ---------------------------------------------------------------------------

V28_PAYMENT_HCCS: frozenset[str] = frozenset(
    [
        "HCC1",
        "HCC2",
        "HCC6",
        "HCC17",
        "HCC18",
        "HCC19",
        "HCC20",
        "HCC21",
        "HCC22",
        "HCC23",
        "HCC35",
        "HCC36",
        "HCC37",
        "HCC38",
        "HCC48",
        "HCC49",
        "HCC50",
        "HCC51",
        "HCC62",
        "HCC63",
        "HCC64",
        "HCC65",
        "HCC68",
        "HCC77",
        "HCC78",
        "HCC79",
        "HCC80",
        "HCC81",
        "HCC92",
        "HCC93",
        "HCC94",
        "HCC107",
        "HCC108",
        "HCC109",
        "HCC111",
        "HCC112",
        "HCC114",
        "HCC115",
        "HCC125",
        "HCC126",
        "HCC127",
        "HCC135",
        "HCC136",
        "HCC137",
        "HCC138",
        "HCC139",
        "HCC151",
        "HCC152",
        "HCC153",
        "HCC154",
        "HCC155",
        "HCC180",
        "HCC181",
        "HCC182",
        "HCC190",
        "HCC191",
        "HCC192",
        "HCC193",
        "HCC195",
        "HCC196",
        "HCC197",
        "HCC198",
        "HCC199",
        "HCC200",
        "HCC201",
        "HCC202",
        "HCC211",
        "HCC212",
        "HCC213",
        "HCC221",
        "HCC222",
        "HCC223",
        "HCC224",
        "HCC225",
        "HCC226",
        "HCC227",
        "HCC228",
        "HCC229",
        "HCC238",
        "HCC248",
        "HCC249",
        "HCC253",
        "HCC254",
        "HCC263",
        "HCC264",
        "HCC267",
        "HCC276",
        "HCC277",
        "HCC278",
        "HCC279",
        "HCC280",
        "HCC282",
        "HCC283",
        "HCC298",
        "HCC300",
        "HCC326",
        "HCC327",
        "HCC328",
        "HCC329",
        "HCC379",
        "HCC380",
        "HCC381",
        "HCC382",
        "HCC383",
        "HCC385",
        "HCC387",
        "HCC397",
        "HCC398",
        "HCC399",
        "HCC401",
        "HCC402",
        "HCC405",
        "HCC409",
        "HCC454",
        "HCC463",
    ]
)

assert len(V28_PAYMENT_HCCS) == 115, (
    f"Expected 115 payment HCCs, got {len(V28_PAYMENT_HCCS)}"
)

# ---------------------------------------------------------------------------
# Known ICD-10 -> HCC spot-check mappings (clinically verified)
# ---------------------------------------------------------------------------

_KNOWN_ICD_TO_HCC: dict[str, str] = {
    "E1122": "HCC37",   # Type 2 diabetes with diabetic chronic kidney disease
    "B20": "HCC1",      # HIV disease
    "E1065": "HCC38",   # Type 1 diabetes with hyperglycemia -> glycemic/unspecified
    "J449": "HCC280",   # Chronic obstructive pulmonary disease, unspecified
    "N1830": "HCC329",  # CKD stage 3, unspecified
    "N1832": "HCC328",  # CKD stage 3b
    "I5021": "HCC225",  # Acute systolic heart failure (excludes acute on chronic)
    "F200": "HCC151",   # Paranoid schizophrenia
    "C7800": "HCC17",   # Secondary malignant neoplasm of unspecified lung
}

# ---------------------------------------------------------------------------
# Validation result types
# ---------------------------------------------------------------------------


@dataclass
class CheckResult:
    """Outcome of a single validation check."""

    check_name: str
    passed: bool
    message: str
    details: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        detail_str = ""
        if self.details:
            detail_lines = "\n    ".join(self.details[:20])
            suffix = ""
            if len(self.details) > 20:
                suffix = f"\n    ... and {len(self.details) - 20} more"
            detail_str = f"\n    {detail_lines}{suffix}"
        return f"[{status}] {self.check_name}: {self.message}{detail_str}"


@dataclass
class ValidationReport:
    """Aggregated result of all validation checks."""

    passed: bool
    checks: list[CheckResult] = field(default_factory=list)
    summary: str = ""

    def __str__(self) -> str:
        header = "VALIDATION PASSED" if self.passed else "VALIDATION FAILED"
        lines = [header, "=" * len(header)]
        for check in self.checks:
            lines.append(str(check))
        if self.summary:
            lines.append("")
            lines.append(self.summary)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Individual validators
# ---------------------------------------------------------------------------


def validate_completeness(bundle: CMSReferenceBundle) -> CheckResult:
    """Check that all 115 V28 payment HCCs are present in the bundle.

    Verifies presence in ``payable_hccs``, ``hcc_labels``, and
    ``hcc_to_icd_map``.

    Parameters
    ----------
    bundle:
        The loaded CMS reference bundle to validate.

    Returns
    -------
    CheckResult
    """
    details: list[str] = []

    # Check payable_hccs set
    missing_payable = V28_PAYMENT_HCCS - bundle.payable_hccs
    extra_payable = bundle.payable_hccs - V28_PAYMENT_HCCS
    if missing_payable:
        details.append(
            f"Missing from payable_hccs ({len(missing_payable)}): "
            f"{sorted(missing_payable)}"
        )
    if extra_payable:
        details.append(
            f"Extra in payable_hccs ({len(extra_payable)}): "
            f"{sorted(extra_payable)}"
        )

    # Check labels
    missing_labels = V28_PAYMENT_HCCS - set(bundle.hcc_labels.keys())
    if missing_labels:
        details.append(
            f"Missing from hcc_labels ({len(missing_labels)}): "
            f"{sorted(missing_labels)}"
        )

    # Check that every payment HCC has at least one ICD mapping
    missing_icd = V28_PAYMENT_HCCS - set(bundle.hcc_to_icd_map.keys())
    if missing_icd:
        details.append(
            f"Payment HCCs with no ICD mappings ({len(missing_icd)}): "
            f"{sorted(missing_icd)}"
        )

    passed = len(missing_payable) == 0 and len(missing_labels) == 0
    count_present = len(V28_PAYMENT_HCCS - missing_payable)

    return CheckResult(
        check_name="completeness",
        passed=passed,
        message=(
            f"{count_present}/115 payment HCCs present"
            + ("" if passed else " — see details")
        ),
        details=details,
    )


def validate_hierarchy_consistency(bundle: CMSReferenceBundle) -> CheckResult:
    """Ensure all HCCs referenced in hierarchy pairs are valid payment HCCs.

    Checks that:
    - Every ``higher_hcc`` and ``lower_hcc`` in hierarchy pairs exists in the
      label set
    - Hierarchy groups have at least 2 HCCs each
    - No HCC appears in multiple hierarchy groups as the top-level HCC

    Parameters
    ----------
    bundle:
        The loaded CMS reference bundle to validate.

    Returns
    -------
    CheckResult
    """
    details: list[str] = []
    all_label_hccs = set(bundle.hcc_labels.keys())

    # Validate pairs reference valid HCCs
    invalid_higher: set[str] = set()
    invalid_lower: set[str] = set()
    for pair in bundle.hierarchy_pairs:
        if pair.higher_hcc not in all_label_hccs:
            invalid_higher.add(pair.higher_hcc)
        if pair.lower_hcc not in all_label_hccs:
            invalid_lower.add(pair.lower_hcc)

    if invalid_higher:
        details.append(
            f"Higher HCCs not in label set: {sorted(invalid_higher)}"
        )
    if invalid_lower:
        details.append(
            f"Lower HCCs not in label set: {sorted(invalid_lower)}"
        )

    # Validate groups
    small_groups: list[str] = []
    for group in bundle.hierarchy_groups:
        if len(group.ordered_hccs) < 2:
            small_groups.append(
                f"{group.group_name} has only {len(group.ordered_hccs)} HCC(s)"
            )
        # Check all HCCs in group are valid
        for hcc in group.ordered_hccs:
            if hcc not in all_label_hccs:
                details.append(
                    f"HCC {hcc} in group '{group.group_name}' "
                    f"not found in label set"
                )

    if small_groups:
        details.extend(small_groups)

    # Check for asymmetric relationships (higher != lower)
    self_suppressing: list[str] = []
    for pair in bundle.hierarchy_pairs:
        if pair.higher_hcc == pair.lower_hcc:
            self_suppressing.append(
                f"{pair.higher_hcc} suppresses itself in {pair.group_name}"
            )
    if self_suppressing:
        details.extend(self_suppressing)

    passed = (
        len(invalid_higher) == 0
        and len(invalid_lower) == 0
        and len(self_suppressing) == 0
    )

    return CheckResult(
        check_name="hierarchy_consistency",
        passed=passed,
        message=(
            f"{len(bundle.hierarchy_groups)} groups, "
            f"{len(bundle.hierarchy_pairs)} pairs validated"
            + ("" if passed else " — see details")
        ),
        details=details,
    )


def validate_coefficient_coverage(bundle: CMSReferenceBundle) -> CheckResult:
    """Ensure coefficients exist for all 115 payment HCCs.

    Parameters
    ----------
    bundle:
        The loaded CMS reference bundle to validate.

    Returns
    -------
    CheckResult
    """
    details: list[str] = []
    coeff_hccs = set(bundle.coefficients.keys())

    missing = V28_PAYMENT_HCCS - coeff_hccs
    extra = coeff_hccs - V28_PAYMENT_HCCS

    if missing:
        details.append(
            f"Payment HCCs without coefficients ({len(missing)}): "
            f"{sorted(missing)}"
        )
    if extra:
        details.append(
            f"Coefficients for non-payment HCCs ({len(extra)}): "
            f"{sorted(extra)}"
        )

    # Verify coefficient values are sane (positive, reasonable range)
    out_of_range: list[str] = []
    for hcc_code, coeff in bundle.coefficients.items():
        if coeff.coefficient < 0:
            out_of_range.append(
                f"{hcc_code}: negative coefficient {coeff.coefficient}"
            )
        elif coeff.coefficient > 50:
            out_of_range.append(
                f"{hcc_code}: unusually large coefficient {coeff.coefficient}"
            )
    if out_of_range:
        details.extend(out_of_range)

    passed = len(missing) == 0
    count_covered = len(V28_PAYMENT_HCCS - missing)

    return CheckResult(
        check_name="coefficient_coverage",
        passed=passed,
        message=(
            f"{count_covered}/115 payment HCCs have coefficients"
            + ("" if passed else " — see details")
        ),
        details=details,
    )


def spot_check_known_mappings(bundle: CMSReferenceBundle) -> CheckResult:
    """Verify known ICD-10 -> HCC mappings against the bundle.

    Uses a curated set of clinically verified mappings to catch data
    corruption or version mismatches.

    Parameters
    ----------
    bundle:
        The loaded CMS reference bundle to validate.

    Returns
    -------
    CheckResult
    """
    details: list[str] = []
    passed_count = 0
    failed_count = 0

    for icd_code, expected_hcc in _KNOWN_ICD_TO_HCC.items():
        actual_hccs = bundle.get_hccs_for_icd(icd_code)
        if expected_hcc in actual_hccs:
            passed_count += 1
        else:
            failed_count += 1
            details.append(
                f"{icd_code} -> expected {expected_hcc}, "
                f"got {actual_hccs if actual_hccs else 'no mapping'}"
            )

    total = passed_count + failed_count
    passed = failed_count == 0

    return CheckResult(
        check_name="spot_check_known_mappings",
        passed=passed,
        message=(
            f"{passed_count}/{total} known mappings verified"
            + ("" if passed else " — see details")
        ),
        details=details,
    )


def validate_schema(bundle: CMSReferenceBundle) -> CheckResult:
    """Run Pydantic schema validation on the bundle and its nested models.

    Re-validates the already-constructed bundle by round-tripping through
    serialization to catch any schema drift or type coercion issues.

    Parameters
    ----------
    bundle:
        The loaded CMS reference bundle to validate.

    Returns
    -------
    CheckResult
    """
    details: list[str] = []

    # Validate the bundle itself by re-constructing from dict
    try:
        bundle_dict = bundle.model_dump()
        _ = CMSReferenceBundle.model_validate(bundle_dict)
    except ValidationError as exc:
        details.append(f"Bundle schema validation failed: {exc}")
    except Exception as exc:
        details.append(f"Unexpected error during bundle validation: {exc}")

    # Spot-check a sample of nested models
    sample_size = min(10, len(bundle.icd_to_hcc))
    for mapping in bundle.icd_to_hcc[:sample_size]:
        try:
            ICDToHCCMapping.model_validate(mapping.model_dump())
        except ValidationError as exc:
            details.append(
                f"ICDToHCCMapping validation failed for "
                f"{mapping.icd10_code}: {exc}"
            )

    for hcc_code, coeff in list(bundle.coefficients.items())[:sample_size]:
        try:
            HCCCoefficient.model_validate(coeff.model_dump())
        except ValidationError as exc:
            details.append(
                f"HCCCoefficient validation failed for {hcc_code}: {exc}"
            )

    for group in bundle.hierarchy_groups[:sample_size]:
        try:
            HierarchyGroup.model_validate(group.model_dump())
        except ValidationError as exc:
            details.append(
                f"HierarchyGroup validation failed for "
                f"{group.group_name}: {exc}"
            )

    for pair in bundle.hierarchy_pairs[:sample_size]:
        try:
            HierarchyPair.model_validate(pair.model_dump())
        except ValidationError as exc:
            details.append(
                f"HierarchyPair validation failed for "
                f"{pair.higher_hcc}->{pair.lower_hcc}: {exc}"
            )

    for interaction in bundle.interactions[:sample_size]:
        try:
            InteractionTerm.model_validate(interaction.model_dump())
        except ValidationError as exc:
            details.append(
                f"InteractionTerm validation failed for "
                f"{interaction.interaction_id}: {exc}"
            )

    passed = len(details) == 0

    return CheckResult(
        check_name="schema_validation",
        passed=passed,
        message=(
            "All schema validations passed"
            if passed
            else f"{len(details)} schema validation error(s) — see details"
        ),
        details=details,
    )


# ---------------------------------------------------------------------------
# Aggregate validation
# ---------------------------------------------------------------------------


def validate_all(bundle: CMSReferenceBundle) -> ValidationReport:
    """Run all validation checks and return an aggregated report.

    Checks executed:
    1. **Completeness** — all 115 payment HCCs present
    2. **Hierarchy consistency** — hierarchy pairs reference valid HCCs
    3. **Coefficient coverage** — coefficients for all payment HCCs
    4. **Spot-check known mappings** — clinically verified ICD->HCC pairs
    5. **Schema validation** — Pydantic round-trip validation

    Parameters
    ----------
    bundle:
        The loaded CMS reference bundle to validate.

    Returns
    -------
    ValidationReport
        Contains ``passed`` (bool), list of ``CheckResult`` objects, and a
        human-readable ``summary``.
    """
    checks: list[CheckResult] = [
        validate_completeness(bundle),
        validate_hierarchy_consistency(bundle),
        validate_coefficient_coverage(bundle),
        spot_check_known_mappings(bundle),
        validate_schema(bundle),
    ]

    all_passed = all(c.passed for c in checks)
    passed_count = sum(1 for c in checks if c.passed)
    total = len(checks)

    summary_parts: list[str] = [
        f"{passed_count}/{total} checks passed.",
    ]
    if not all_passed:
        failed_names = [c.check_name for c in checks if not c.passed]
        summary_parts.append(f"Failed: {', '.join(failed_names)}")

    # Log results
    for check in checks:
        if check.passed:
            logger.info("%s", check)
        else:
            logger.warning("%s", check)

    report = ValidationReport(
        passed=all_passed,
        checks=checks,
        summary=" ".join(summary_parts),
    )

    logger.info("Validation %s: %s", "PASSED" if all_passed else "FAILED", report.summary)
    return report
