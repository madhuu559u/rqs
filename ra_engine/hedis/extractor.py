"""HEDIS candidate generation and verification from clinical notes.

Examines clinical note text and ICD codes to determine which HEDIS
quality measures apply to a patient and whether the evidence in the
note supports compliance (met/not_met/excluded/unknown).

Usage::

    from ra_engine.hedis.extractor import HEDISExtractor

    extractor = HEDISExtractor()
    hedis_layer = extractor.extract(
        note_text="... clinical note ...",
        icd_codes=["E11.9", "I10"],
    )
    for measure in hedis_layer.measures:
        print(f"{measure.measure_id}: {measure.status}")
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from ra_engine.hedis.measures import (
    HEDISMeasureDefinition,
    MeasureCriterion,
    get_measure,
    list_measures,
)
from ra_engine.verifier.schemas import (
    EvidenceSpan,
    HEDISLayer,
    HEDISMeasure,
    HEDISRequiredElements,
)

logger = logging.getLogger(__name__)

# Regex for extracting blood pressure readings from clinical text.
_BP_PATTERN = re.compile(
    r"""
    (?:BP|blood\s+pressure|B\.P\.)  # BP label
    \s*[:\s=]*\s*                    # separator
    (\d{2,3})                        # systolic
    \s*/\s*                          # slash separator
    (\d{2,3})                        # diastolic
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Regex for HbA1c values in clinical text.
_HBA1C_PATTERN = re.compile(
    r"""
    (?:HbA1c|A1[Cc]|hemoglobin\s+A1c|glycated\s+hemoglobin|glycosylated\s+hemoglobin)
    \s*[:\s=]*\s*
    (\d{1,2}(?:\.\d{1,2})?)         # numeric value
    \s*%?                            # optional percent sign
    """,
    re.IGNORECASE | re.VERBOSE,
)


class HEDISExtractor:
    """Extract HEDIS measure compliance from clinical notes.

    Parameters
    ----------
    measures_registry : dict[str, HEDISMeasureDefinition] | None
        Optional custom measure registry.  If ``None``, uses the
        global registry from ``ra_engine.hedis.measures``.
    """

    def __init__(
        self,
        measures_registry: Optional[dict[str, HEDISMeasureDefinition]] = None,
    ) -> None:
        self._custom_registry = measures_registry
        logger.debug("HEDISExtractor initialized.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(
        self,
        note_text: str,
        icd_codes: list[str],
    ) -> HEDISLayer:
        """Extract HEDIS measure compliance from a clinical note.

        Parameters
        ----------
        note_text : str
            Full clinical note text.
        icd_codes : list[str]
            ICD-10 codes associated with the encounter (e.g.,
            ``["E11.9", "I10"]``).

        Returns
        -------
        HEDISLayer
            Layer containing compliance status for each applicable
            HEDIS measure.
        """
        measures_out: list[HEDISMeasure] = []
        measure_ids = self._get_measure_ids()

        for measure_id in measure_ids:
            definition = self._get_definition(measure_id)
            if definition is None:
                continue

            # Step 1: Check denominator -- is this measure applicable?
            denom_met = self._check_denominator(note_text, icd_codes, definition)
            if not denom_met:
                continue

            # Step 2: Check exclusions
            excluded = self._check_exclusions(note_text, icd_codes, definition)
            if excluded:
                measures_out.append(
                    HEDISMeasure(
                        measure_id=measure_id,
                        status="excluded",
                        evidence=[],
                        required_elements=self._build_required_elements(definition),
                        confidence=0.9,
                    )
                )
                continue

            # Step 3: Check numerator -- is the measure met?
            numer_met, evidence_spans = self._check_numerator(
                note_text, definition
            )

            if numer_met:
                status = "met"
                confidence = min(0.95, 0.7 + 0.05 * len(evidence_spans))
            elif evidence_spans:
                # Some evidence found but not conclusive
                status = "unknown"
                confidence = 0.4
            else:
                status = "not_met"
                confidence = 0.6

            measures_out.append(
                HEDISMeasure(
                    measure_id=measure_id,
                    status=status,
                    evidence=evidence_spans,
                    required_elements=self._build_required_elements(definition),
                    confidence=round(confidence, 2),
                )
            )

        return HEDISLayer(measures=measures_out)

    # ------------------------------------------------------------------
    # Denominator checking
    # ------------------------------------------------------------------

    def _check_denominator(
        self,
        note_text: str,
        icd_codes: list[str],
        measure: HEDISMeasureDefinition,
    ) -> bool:
        """Determine if the patient meets denominator criteria.

        All denominator criteria must be satisfied for the measure
        to be applicable.

        Parameters
        ----------
        note_text : str
            Full clinical note text.
        icd_codes : list[str]
            ICD-10 codes for the encounter.
        measure : HEDISMeasureDefinition
            The measure definition.

        Returns
        -------
        bool
            ``True`` if the patient is in the denominator population.
        """
        if not measure.denominator_criteria:
            # No denominator criteria means the measure applies to everyone.
            return True

        for criterion in measure.denominator_criteria:
            if not self._evaluate_criterion(note_text, icd_codes, criterion):
                return False

        return True

    # ------------------------------------------------------------------
    # Numerator checking
    # ------------------------------------------------------------------

    def _check_numerator(
        self,
        note_text: str,
        measure: HEDISMeasureDefinition,
    ) -> tuple[bool, list[EvidenceSpan]]:
        """Check if the numerator criteria are met.

        At least one numerator criterion must be satisfied for the
        measure to be considered met.

        Parameters
        ----------
        note_text : str
            Full clinical note text.
        measure : HEDISMeasureDefinition
            The measure definition.

        Returns
        -------
        tuple[bool, list[EvidenceSpan]]
            ``(is_met, evidence_spans)`` where *is_met* is ``True`` if
            at least one numerator criterion is satisfied.
        """
        if not measure.numerator_criteria:
            return False, []

        all_evidence: list[EvidenceSpan] = []
        any_met = False

        for criterion in measure.numerator_criteria:
            spans = self._search_evidence(note_text, criterion)
            if spans:
                any_met = True
                all_evidence.extend(spans)

        # Special handling for CBP: check whether a BP reading exists
        # in the note and whether it is controlled, even if the
        # observation text patterns did not match literally.
        if measure.measure_id == "HEDIS_CBP":
            bp_matches = list(_BP_PATTERN.finditer(note_text))
            if bp_matches:
                # We found at least one BP reading in the note
                bp_controlled = self._check_bp_controlled(note_text)
                # Build evidence span from the last BP reading
                last_bp = bp_matches[-1]
                ctx_start = max(0, last_bp.start() - 30)
                ctx_end = min(len(note_text), last_bp.end() + 30)
                bp_evidence = EvidenceSpan(
                    start=last_bp.start(),
                    end=last_bp.end(),
                    text=note_text[ctx_start:ctx_end].strip(),
                    section="vitals",
                )
                all_evidence.append(bp_evidence)

                if bp_controlled:
                    any_met = True
                else:
                    # BP found but not controlled -- measure not met
                    any_met = False

        return any_met, all_evidence

    # ------------------------------------------------------------------
    # Exclusion checking
    # ------------------------------------------------------------------

    def _check_exclusions(
        self,
        note_text: str,
        icd_codes: list[str],
        measure: HEDISMeasureDefinition,
    ) -> bool:
        """Check if any exclusion criteria are met.

        If any exclusion criterion is satisfied, the patient is
        excluded from the measure.

        Parameters
        ----------
        note_text : str
            Full clinical note text.
        icd_codes : list[str]
            ICD-10 codes for the encounter.
        measure : HEDISMeasureDefinition
            The measure definition.

        Returns
        -------
        bool
            ``True`` if the patient should be excluded.
        """
        for criterion in measure.exclusion_criteria:
            if self._evaluate_criterion(note_text, icd_codes, criterion):
                logger.debug(
                    "Exclusion met for %s: %s",
                    measure.measure_id,
                    criterion.description,
                )
                return True
        return False

    # ------------------------------------------------------------------
    # Evidence search
    # ------------------------------------------------------------------

    def _search_evidence(
        self,
        note_text: str,
        criterion: MeasureCriterion,
    ) -> list[EvidenceSpan]:
        """Search the clinical note for evidence matching a criterion.

        Parameters
        ----------
        note_text : str
            Full clinical note text.
        criterion : MeasureCriterion
            The criterion to search for.

        Returns
        -------
        list[EvidenceSpan]
            List of evidence spans found in the note.
        """
        spans: list[EvidenceSpan] = []
        note_lower = note_text.lower()

        if criterion.criterion_type == "cpt_code":
            # CPT codes may appear in the note text (less common)
            for code in criterion.codes:
                for match in re.finditer(re.escape(code), note_text):
                    spans.append(
                        EvidenceSpan(
                            start=match.start(),
                            end=match.end(),
                            text=match.group(),
                            section="procedure_codes",
                        )
                    )

        elif criterion.criterion_type == "observation":
            # Free-text observation patterns
            for pattern in criterion.codes:
                pattern_re = re.compile(re.escape(pattern.lower()))
                for match in pattern_re.finditer(note_lower):
                    # Get the surrounding context (up to 50 chars each side)
                    ctx_start = max(0, match.start() - 50)
                    ctx_end = min(len(note_text), match.end() + 50)
                    context_text = note_text[ctx_start:ctx_end].strip()

                    spans.append(
                        EvidenceSpan(
                            start=match.start(),
                            end=match.end(),
                            text=context_text,
                            section="clinical_note",
                        )
                    )

        elif criterion.criterion_type == "lab_value":
            # Lab value patterns (e.g., HbA1c, BP)
            for pattern in criterion.codes:
                pattern_re = re.compile(re.escape(pattern.lower()))
                for match in pattern_re.finditer(note_lower):
                    ctx_start = max(0, match.start() - 30)
                    ctx_end = min(len(note_text), match.end() + 50)
                    context_text = note_text[ctx_start:ctx_end].strip()

                    spans.append(
                        EvidenceSpan(
                            start=match.start(),
                            end=match.end(),
                            text=context_text,
                            section="lab_results",
                        )
                    )

        elif criterion.criterion_type == "medication":
            # Medication mentions
            for med_name in criterion.codes:
                med_re = re.compile(re.escape(med_name.lower()))
                for match in med_re.finditer(note_lower):
                    ctx_start = max(0, match.start() - 30)
                    ctx_end = min(len(note_text), match.end() + 30)
                    context_text = note_text[ctx_start:ctx_end].strip()

                    spans.append(
                        EvidenceSpan(
                            start=match.start(),
                            end=match.end(),
                            text=context_text,
                            section="medications",
                        )
                    )

        return spans

    # ------------------------------------------------------------------
    # Criterion evaluation
    # ------------------------------------------------------------------

    def _evaluate_criterion(
        self,
        note_text: str,
        icd_codes: list[str],
        criterion: MeasureCriterion,
    ) -> bool:
        """Evaluate whether a single criterion is satisfied.

        Parameters
        ----------
        note_text : str
            Full clinical note text.
        icd_codes : list[str]
            ICD-10 codes for the encounter.
        criterion : MeasureCriterion
            The criterion to evaluate.

        Returns
        -------
        bool
            ``True`` if the criterion is met.
        """
        if criterion.criterion_type == "icd_code":
            return self._check_icd_criterion(icd_codes, criterion)

        elif criterion.criterion_type == "age_range":
            # Age criteria are metadata-dependent; we look for age
            # mentions in the note text as a heuristic.
            return self._check_age_criterion_in_text(note_text, criterion)

        elif criterion.criterion_type == "gender":
            return self._check_gender_criterion_in_text(note_text, criterion)

        elif criterion.criterion_type in ("cpt_code", "observation", "lab_value", "medication"):
            evidence = self._search_evidence(note_text, criterion)
            return len(evidence) > 0

        else:
            logger.warning(
                "Unknown criterion type %r; skipping.",
                criterion.criterion_type,
            )
            return False

    def _check_icd_criterion(
        self,
        icd_codes: list[str],
        criterion: MeasureCriterion,
    ) -> bool:
        """Check if any encounter ICD code matches the criterion codes.

        Uses prefix matching: criterion code ``"E11"`` matches patient
        codes ``"E11.9"``, ``"E11.65"``, etc.

        Parameters
        ----------
        icd_codes : list[str]
            Patient's ICD-10 codes.
        criterion : MeasureCriterion
            The ICD code criterion.

        Returns
        -------
        bool
        """
        normalized_patient = [
            c.strip().upper().replace(".", "") for c in icd_codes
        ]
        criterion_prefixes = [
            c.strip().upper().replace(".", "") for c in criterion.codes
        ]

        for patient_code in normalized_patient:
            for prefix in criterion_prefixes:
                if patient_code.startswith(prefix):
                    return True
        return False

    def _check_age_criterion_in_text(
        self,
        note_text: str,
        criterion: MeasureCriterion,
    ) -> bool:
        """Heuristic: check for age mentions in the note text.

        Extracts age from patterns like "72 year old", "Age: 65",
        "72 y.o." and checks against the criterion's age range.

        If no age can be extracted, we assume the criterion is met
        (to avoid false-negative exclusions; age should be verified
        from demographics).

        Parameters
        ----------
        note_text : str
            Full clinical note text.
        criterion : MeasureCriterion
            The age range criterion (e.g., codes=["45-75"]).

        Returns
        -------
        bool
        """
        # Parse the age range from criterion
        if not criterion.codes:
            return True

        range_str = criterion.codes[0]
        parts = range_str.split("-")
        if len(parts) != 2:
            return True

        try:
            min_age = int(parts[0])
            max_age = int(parts[1])
        except ValueError:
            return True

        # Extract age from note text
        age_patterns = [
            r"(\d{1,3})\s*[-]?\s*(?:year|yr|y\.?o\.?|y/o)\s*(?:old)?",
            r"(?:age|aged)\s*[:\s]*\s*(\d{1,3})",
        ]

        for pattern in age_patterns:
            match = re.search(pattern, note_text, re.IGNORECASE)
            if match:
                try:
                    age = int(match.group(1))
                    return min_age <= age <= max_age
                except (ValueError, IndexError):
                    continue

        # Could not extract age from text -- assume criterion is met.
        # Demographic age validation should happen upstream.
        return True

    def _check_gender_criterion_in_text(
        self,
        note_text: str,
        criterion: MeasureCriterion,
    ) -> bool:
        """Heuristic: check for gender mentions in the note text.

        Parameters
        ----------
        note_text : str
            Full clinical note text.
        criterion : MeasureCriterion
            The gender criterion (e.g., codes=["F"]).

        Returns
        -------
        bool
        """
        if not criterion.codes:
            return True

        target_gender = criterion.codes[0].upper()
        note_lower = note_text.lower()

        if target_gender == "F":
            female_indicators = [
                r"\b(?:female|woman|she\b|her\b|lady|mrs\.?|ms\.?)",
                r"\b\d+\s*(?:year|yr|y\.?o\.?)\s*(?:old\s+)?(?:female|woman|f\b)",
            ]
            for pattern in female_indicators:
                if re.search(pattern, note_lower):
                    return True
            # If no explicit gender found, cannot confirm -- return True
            # to avoid false negatives. Demographics should validate.
            return True

        elif target_gender == "M":
            male_indicators = [
                r"\b(?:male|man|he\b|his\b|gentleman|mr\.?)",
                r"\b\d+\s*(?:year|yr|y\.?o\.?)\s*(?:old\s+)?(?:male|man|m\b)",
            ]
            for pattern in male_indicators:
                if re.search(pattern, note_lower):
                    return True
            return True

        return True

    # ------------------------------------------------------------------
    # Special clinical checks
    # ------------------------------------------------------------------

    def _check_bp_controlled(self, note_text: str) -> bool:
        """Check if blood pressure is controlled (< 140/90 mmHg).

        Parameters
        ----------
        note_text : str
            Full clinical note text.

        Returns
        -------
        bool
            ``True`` if the most recent BP reading is < 140/90.
        """
        matches = list(_BP_PATTERN.finditer(note_text))
        if not matches:
            # No BP reading found; cannot confirm control
            return False

        # Use the last (most recent) BP reading
        last_match = matches[-1]
        try:
            systolic = int(last_match.group(1))
            diastolic = int(last_match.group(2))
        except (ValueError, IndexError):
            return False

        return systolic < 140 and diastolic < 90

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_measure_ids(self) -> list[str]:
        """Get all measure IDs from the appropriate registry."""
        if self._custom_registry is not None:
            return sorted(self._custom_registry.keys())
        return list_measures()

    def _get_definition(
        self, measure_id: str
    ) -> Optional[HEDISMeasureDefinition]:
        """Get a measure definition from the appropriate registry."""
        if self._custom_registry is not None:
            return self._custom_registry.get(measure_id)
        return get_measure(measure_id)

    @staticmethod
    def _build_required_elements(
        measure: HEDISMeasureDefinition,
    ) -> HEDISRequiredElements:
        """Build the required elements summary for a measure.

        Parameters
        ----------
        measure : HEDISMeasureDefinition
            The measure definition.

        Returns
        -------
        HEDISRequiredElements
        """
        return HEDISRequiredElements(
            numerator=[c.description for c in measure.numerator_criteria],
            denominator=[c.description for c in measure.denominator_criteria],
            exclusions=[c.description for c in measure.exclusion_criteria],
        )

    def __repr__(self) -> str:
        source = "custom" if self._custom_registry else "global"
        return f"HEDISExtractor(registry={source})"
