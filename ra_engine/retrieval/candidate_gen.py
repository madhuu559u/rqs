"""Generate ranked ICD-10 candidates for each predicted HCC.

Merges two evidence sources:
1. **CMS mapping** -- every ICD-10 code that the CMS crosswalk says maps
   to the predicted HCC (high recall, no note relevance signal).
2. **TF-IDF retrieval** -- ICD-10 codes whose descriptions are textually
   similar to the clinical note (high precision, note-grounded).

Results are merged, deduplicated, and scored with optional section-based
boosts so that codes found in the Assessment/Plan section rank higher.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class CandidateICD:
    """A single ICD candidate generated for a predicted HCC."""

    icd_code: str
    description: str = ""
    source_hcc: str = ""
    relevance_score: float = 0.0
    source: str = "cms_map"  # "cms_map" | "retrieval" | "both"


# Section boost multipliers for clinical note sections.
_SECTION_BOOSTS: dict[str, float] = {
    "assessment": 1.5,
    "assessment and plan": 1.5,
    "assessment/plan": 1.5,
    "a/p": 1.5,
    "plan": 1.5,
    "impression": 1.4,
    "impression and plan": 1.4,
    "hpi": 1.2,
    "history of present illness": 1.2,
    "hospital course": 1.2,
    "problem list": 1.3,
    "active problems": 1.3,
    "diagnoses": 1.4,
    "discharge diagnoses": 1.4,
    "discharge diagnosis": 1.4,
    "past medical history": 1.1,
    "pmh": 1.1,
    "medical history": 1.1,
    "review of systems": 1.0,
    "ros": 1.0,
    "physical exam": 0.9,
    "pe": 0.9,
    "vitals": 0.8,
    "labs": 0.8,
    "laboratory": 0.8,
    "medications": 0.9,
    "social history": 0.8,
    "family history": 0.7,
}


class CandidateGenerator:
    """Generate ranked ICD-10 candidates for ML-predicted HCCs.

    Combines CMS crosswalk lookups with TF-IDF retrieval against the
    clinical note to produce a ranked shortlist per HCC.

    Parameters
    ----------
    icd_catalog : ICDCatalog
        Populated ICD catalog for code lookups and HCC->ICD reverse mapping.
    icd_index : ICDIndex
        Built TF-IDF index for text-based retrieval.
    cms_bundle : CMSReferenceBundle | None
        Optional pre-loaded CMS bundle.  If provided, it is used for
        HCC->ICD lookups; otherwise the catalog's reverse index is used.
    """

    def __init__(
        self,
        icd_catalog,
        icd_index,
        cms_bundle=None,
    ) -> None:
        from ra_engine.retrieval.icd_catalog import ICDCatalog
        from ra_engine.retrieval.index import ICDIndex

        self._catalog: ICDCatalog = icd_catalog
        self._index: ICDIndex = icd_index
        self._cms_bundle = cms_bundle

    # ------------------------------------------------------------------
    # Per-HCC generation
    # ------------------------------------------------------------------

    def generate_for_hcc(
        self,
        hcc_code: str,
        note_text: str,
        top_k: int = 10,
    ) -> list[CandidateICD]:
        """Generate ICD candidates for a single predicted HCC.

        Steps
        -----
        1. Retrieve every ICD code that CMS maps to this HCC.
        2. Search the note text against ICD descriptions via TF-IDF.
        3. Merge, deduplicate, and rank by combined relevance score.

        Parameters
        ----------
        hcc_code : str
            The predicted HCC code (e.g. ``"HCC37"``).
        note_text : str
            The full clinical note text.
        top_k : int
            Maximum candidates to return.

        Returns
        -------
        list[CandidateICD]
        """
        hcc_norm = self._normalize_hcc(hcc_code)

        # 1) CMS crosswalk: all ICDs that map to this HCC
        cms_candidates = self._get_cms_mapped_icds(hcc_norm)

        # 2) TF-IDF retrieval against note text
        retrieval_candidates = self._retrieve_from_note(note_text, top_k=top_k * 3)

        # Filter retrieval results to only those that actually map to this HCC
        retrieval_for_hcc: dict[str, float] = {}
        for icd_code, score in retrieval_candidates:
            entry = self._catalog.get_by_code(icd_code)
            if entry and hcc_norm in [h.upper() for h in entry.mapped_hccs]:
                retrieval_for_hcc[icd_code] = score

        # 3) Detect note section for boost
        section_boost = self._detect_section_boost(note_text)

        # 4) Merge and score
        merged: dict[str, CandidateICD] = {}

        # Add CMS-mapped codes with base score
        for icd_code, description in cms_candidates.items():
            base_score = 0.3  # Baseline score for being in the CMS crosswalk
            merged[icd_code] = CandidateICD(
                icd_code=icd_code,
                description=description,
                source_hcc=hcc_norm,
                relevance_score=base_score,
                source="cms_map",
            )

        # Overlay retrieval scores
        for icd_code, tfidf_score in retrieval_for_hcc.items():
            boosted_score = tfidf_score * section_boost
            if icd_code in merged:
                # Both sources: combine scores and mark source
                existing = merged[icd_code]
                existing.relevance_score = min(
                    existing.relevance_score + boosted_score, 1.0
                )
                existing.source = "both"
            else:
                # Retrieval-only (still maps to HCC but wasn't in CMS list
                # -- this shouldn't normally happen, but handle gracefully)
                entry = self._catalog.get_by_code(icd_code)
                desc = entry.description if entry else ""
                merged[icd_code] = CandidateICD(
                    icd_code=icd_code,
                    description=desc,
                    source_hcc=hcc_norm,
                    relevance_score=min(boosted_score, 1.0),
                    source="retrieval",
                )

        # Sort by relevance score descending, then by code for stability
        ranked = sorted(
            merged.values(),
            key=lambda c: (-c.relevance_score, c.icd_code),
        )

        return ranked[:top_k]

    # ------------------------------------------------------------------
    # Per-note generation (batch over HCCs)
    # ------------------------------------------------------------------

    def generate_for_note(
        self,
        hcc_predictions: list[tuple[str, float]],
        note_text: str,
        top_k_per_hcc: int = 10,
    ) -> list[CandidateICD]:
        """Generate ICD candidates for all predicted HCCs in a note.

        Parameters
        ----------
        hcc_predictions : list[tuple[str, float]]
            ``[(hcc_code, prediction_score), ...]``.
        note_text : str
            The full clinical note text.
        top_k_per_hcc : int
            Maximum candidates per HCC.

        Returns
        -------
        list[CandidateICD]
            All candidates across all HCCs, deduplicated (keeping the
            highest-scoring entry if an ICD appears for multiple HCCs).
        """
        # Pre-compute retrieval once for the entire note
        retrieval_results = self._retrieve_from_note(note_text, top_k=100)
        retrieval_map: dict[str, float] = {
            code: score for code, score in retrieval_results
        }

        section_boost = self._detect_section_boost(note_text)

        all_candidates: dict[str, CandidateICD] = {}

        for hcc_code, pred_score in hcc_predictions:
            hcc_norm = self._normalize_hcc(hcc_code)
            cms_candidates = self._get_cms_mapped_icds(hcc_norm)

            for icd_code, description in cms_candidates.items():
                tfidf_score = retrieval_map.get(icd_code, 0.0)
                base_score = 0.3  # CMS baseline
                combined = base_score + (tfidf_score * section_boost)
                # Weight by prediction confidence
                combined *= min(pred_score + 0.5, 1.0)
                combined = min(combined, 1.0)

                source = "both" if tfidf_score > 0 else "cms_map"

                if icd_code in all_candidates:
                    existing = all_candidates[icd_code]
                    if combined > existing.relevance_score:
                        existing.relevance_score = combined
                        existing.source_hcc = hcc_norm
                        existing.source = source
                else:
                    all_candidates[icd_code] = CandidateICD(
                        icd_code=icd_code,
                        description=description,
                        source_hcc=hcc_norm,
                        relevance_score=combined,
                        source=source,
                    )

        # Sort globally
        ranked = sorted(
            all_candidates.values(),
            key=lambda c: (-c.relevance_score, c.icd_code),
        )

        return ranked

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_cms_mapped_icds(self, hcc_norm: str) -> dict[str, str]:
        """Return ``{icd_code: description}`` for all ICDs mapped to *hcc*.

        Uses the CMS bundle if available; falls back to the catalog's
        reverse index.
        """
        result: dict[str, str] = {}

        if self._cms_bundle is not None:
            icd_codes = self._cms_bundle.get_icds_for_hcc(hcc_norm)
            for icd in icd_codes:
                entry = self._catalog.get_by_code(icd)
                result[icd] = entry.description if entry else ""
        else:
            entries = self._catalog.get_by_hcc(hcc_norm)
            for entry in entries:
                result[entry.code] = entry.description

        return result

    def _retrieve_from_note(
        self, note_text: str, top_k: int = 60
    ) -> list[tuple[str, float]]:
        """Run TF-IDF search using the note text as query.

        For long notes, extract key phrases rather than submitting the
        full text (which would dilute signal).
        """
        if not self._index.is_built:
            return []

        # For very long notes, truncate to a reasonable query length.
        # TF-IDF works best with focused queries.
        query_text = note_text
        if len(query_text) > 3000:
            # Prefer the first 3000 chars which often contain
            # chief complaint, HPI, and assessment
            query_text = query_text[:3000]

        return self._index.search(query_text, top_k=top_k)

    def _detect_section_boost(self, note_text: str) -> float:
        """Detect the dominant clinical section and return its boost.

        Uses a simple heuristic: looks for section headers in the text
        and returns the boost for the highest-priority section found.
        """
        text_lower = note_text.lower()

        # Look for section headers (e.g. "ASSESSMENT AND PLAN:" or
        # "Assessment/Plan\n")
        best_boost = 1.0
        best_priority = -1

        # Priority order: higher index = higher priority
        priority_sections = [
            ("family history", 0),
            ("social history", 1),
            ("vitals", 2),
            ("labs", 2),
            ("physical exam", 3),
            ("review of systems", 3),
            ("medications", 4),
            ("past medical history", 5),
            ("hospital course", 6),
            ("history of present illness", 7),
            ("hpi", 7),
            ("problem list", 8),
            ("diagnoses", 8),
            ("impression", 9),
            ("assessment and plan", 10),
            ("assessment/plan", 10),
            ("assessment", 10),
            ("plan", 10),
        ]

        for section_name, priority in priority_sections:
            # Look for section header pattern
            pattern = re.compile(
                rf"(?:^|\n)\s*{re.escape(section_name)}\s*[:\-\n]",
                re.IGNORECASE,
            )
            if pattern.search(text_lower):
                if priority > best_priority:
                    best_priority = priority
                    best_boost = _SECTION_BOOSTS.get(section_name, 1.0)

        return best_boost

    @staticmethod
    def _section_boost(section_name: str) -> float:
        """Return the boost multiplier for a given clinical section.

        Parameters
        ----------
        section_name : str
            Section heading (case-insensitive).

        Returns
        -------
        float
            Multiplier (default 1.0 for unknown sections).
        """
        return _SECTION_BOOSTS.get(section_name.lower().strip(), 1.0)

    @staticmethod
    def _normalize_hcc(hcc: str) -> str:
        """Normalize HCC code to uppercase ``HCCnnn``."""
        hcc = hcc.strip().upper()
        if not hcc.startswith("HCC"):
            hcc = f"HCC{hcc}"
        return hcc

    def __repr__(self) -> str:
        return (
            f"CandidateGenerator("
            f"catalog={self._catalog!r}, "
            f"index={self._index!r})"
        )
