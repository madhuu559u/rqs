"""Deterministic guardrails applied after LLM verification.

Responsibilities:
  - Validate that evidence spans actually exist in the note text
  - Run context tagger (negation, historical, hypothetical, family) on spans
  - Gate out codes whose evidence is entirely excluded by context
  - Enforce schema invariants
  - Compute per-code audit risk level
"""

from __future__ import annotations

import logging
from copy import deepcopy
from typing import Protocol, runtime_checkable

from ra_engine.verifier.schemas import (
    ContextFlags,
    EvidenceSpan,
    LLMVerifiedICD,
    LLMVerifierResponse,
)

logger = logging.getLogger(__name__)


# ── ContextTagger protocol ───────────────────────────────────────
# Any object that implements `tag` can be passed as the context_tagger.

@runtime_checkable
class ContextTaggerProtocol(Protocol):
    """Minimal interface expected from a context tagger."""

    def tag(self, note_text: str, span_text: str) -> ContextFlags:
        """Return context flags for *span_text* within *note_text*."""
        ...


class _NullContextTagger:
    """Fallback tagger that returns default (all-False) flags."""

    def tag(self, note_text: str, span_text: str) -> ContextFlags:
        return ContextFlags()


# ── Guardrails ───────────────────────────────────────────────────

class Guardrails:
    """Deterministic post-processing gate over LLM verifier output.

    Ensures that every verified ICD code:
      1. Has evidence that actually appears in the note (anti-hallucination).
      2. Is not supported solely by negated / historical / hypothetical /
         family-history context.
      3. Has valid confidence values and required schema fields.
      4. Carries an audit-risk label (low / medium / high).
    """

    def __init__(self, context_tagger: ContextTaggerProtocol | None = None) -> None:
        self._tagger: ContextTaggerProtocol = context_tagger or _NullContextTagger()

    # ── public entry point ───────────────────────────────────────

    def apply(
        self,
        note_text: str,
        llm_response: LLMVerifierResponse,
    ) -> LLMVerifierResponse:
        """Apply all guardrail checks and return a corrected response.

        The original *llm_response* is not mutated; a deep copy is used.
        """
        response = deepcopy(llm_response)
        corrected_codes: list[LLMVerifiedICD] = []
        corrections_log: list[str] = []

        for icd in response.verified_codes:
            # 1. Validate evidence spans against note text
            valid_spans = self._validate_evidence_spans(note_text, icd.evidence_spans)
            dropped = len(icd.evidence_spans) - len(valid_spans)
            if dropped > 0:
                corrections_log.append(
                    f"{icd.code}: dropped {dropped} hallucinated evidence span(s)"
                )
            icd.evidence_spans = valid_spans

            # 2. If no valid evidence remains, mark unsupported and skip
            if icd.supported and len(valid_spans) == 0:
                icd.supported = False
                icd.exclusion_reason = "no valid evidence spans after validation"
                corrections_log.append(
                    f"{icd.code}: set supported=False (zero valid spans)"
                )

            # 3. Context gate — check negation/historical/etc.
            icd = self._enforce_context_gate(note_text, icd)

            # 4. Clamp confidence
            original_conf = icd.confidence
            icd.confidence = max(0.0, min(1.0, icd.confidence))
            if icd.confidence != original_conf:
                corrections_log.append(
                    f"{icd.code}: clamped confidence "
                    f"{original_conf} -> {icd.confidence}"
                )

            # 5. Compute audit risk
            icd.audit_risk = self._compute_audit_risk(icd)

            # 6. Enforce schema defaults (description, reasoning)
            if not icd.code:
                corrections_log.append("Skipped entry with empty code")
                continue

            corrected_codes.append(icd)

        response.verified_codes = corrected_codes

        if corrections_log:
            logger.warning(
                "Guardrails applied %d correction(s):\n  %s",
                len(corrections_log),
                "\n  ".join(corrections_log),
            )
        else:
            logger.info("Guardrails: no corrections needed")

        return response

    # ── evidence-span validation (anti-hallucination) ────────────

    @staticmethod
    def _validate_evidence_spans(
        note_text: str,
        spans: list[EvidenceSpan],
    ) -> list[EvidenceSpan]:
        """Keep only spans whose text matches note_text[start:end].

        Also attempts a secondary fallback: if the span text exists
        *somewhere* in the note but the offsets are wrong, correct the
        offsets rather than discarding the span entirely.
        """
        valid: list[EvidenceSpan] = []

        for span in spans:
            # Primary check: exact positional match
            if (
                0 <= span.start < span.end <= len(note_text)
                and note_text[span.start : span.end] == span.text
            ):
                valid.append(span)
                continue

            # Fallback: text exists in note but offsets are wrong
            if span.text and span.text in note_text:
                corrected_start = note_text.index(span.text)
                corrected_end = corrected_start + len(span.text)
                logger.debug(
                    "Corrected span offsets for '%s': (%d,%d) -> (%d,%d)",
                    span.text[:40],
                    span.start,
                    span.end,
                    corrected_start,
                    corrected_end,
                )
                valid.append(
                    EvidenceSpan(
                        start=corrected_start,
                        end=corrected_end,
                        text=span.text,
                        section=span.section,
                    )
                )
                continue

            # Span is truly hallucinated — drop it
            logger.debug(
                "Dropping hallucinated span: code offsets (%d,%d) text='%s'",
                span.start,
                span.end,
                span.text[:60] if span.text else "",
            )

        return valid

    # ── context gate ─────────────────────────────────────────────

    def _enforce_context_gate(
        self,
        note_text: str,
        verified_icd: LLMVerifiedICD,
    ) -> LLMVerifiedICD:
        """If ALL evidence spans are contextually excluded, mark unsupported.

        Contextual exclusions: negated, historical-only, hypothetical,
        family-history-only.
        """
        if not verified_icd.supported or not verified_icd.evidence_spans:
            return verified_icd

        all_excluded = True
        exclusion_reasons: list[str] = []

        for span in verified_icd.evidence_spans:
            flags = self._tagger.tag(note_text, span.text)

            if flags.negated:
                exclusion_reasons.append(f"negated: '{span.text[:40]}'")
            elif flags.historical:
                exclusion_reasons.append(f"historical: '{span.text[:40]}'")
            elif flags.hypothetical:
                exclusion_reasons.append(f"hypothetical: '{span.text[:40]}'")
            elif flags.family:
                exclusion_reasons.append(f"family: '{span.text[:40]}'")
            else:
                # At least one span is active / affirmative
                all_excluded = False

        if all_excluded and exclusion_reasons:
            verified_icd.supported = False
            verified_icd.exclusion_reason = (
                "All evidence excluded by context: "
                + "; ".join(exclusion_reasons)
            )
            logger.info(
                "Context gate excluded %s: %s",
                verified_icd.code,
                verified_icd.exclusion_reason,
            )

        return verified_icd

    # ── audit risk ───────────────────────────────────────────────

    @staticmethod
    def _compute_audit_risk(verified_icd: LLMVerifiedICD) -> str:
        """Compute audit risk level for a verified ICD code.

        - **low**:    confidence >= 0.85, at least one active evidence span,
                      and at least one MEAT element documented.
        - **high**:   confidence < 0.5, OR uncertain context, OR zero MEAT
                      elements.
        - **medium**: everything else.
        """
        confidence = verified_icd.confidence
        meat = verified_icd.meat

        has_meat = bool(
            meat.monitor or meat.evaluate or meat.assess or meat.treat
        )
        has_evidence = len(verified_icd.evidence_spans) > 0

        # High risk indicators
        if confidence < 0.5:
            return "high"
        if not has_meat:
            return "high"
        if not has_evidence:
            return "high"
        if not verified_icd.supported:
            return "high"

        # Low risk: strong confidence + evidence + MEAT
        if confidence >= 0.85 and has_evidence and has_meat:
            return "low"

        return "medium"
