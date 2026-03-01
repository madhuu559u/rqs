"""
ra_engine.inference.analyze
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Main inference entry point: analyze(note_text) -> strict JSON output contract.

Pipeline:
  1) ML HCC predictor -> candidate HCCs
  2) ICD retrieval (K=20 per HCC) -> candidate ICD codes per predicted HCC
  2.5) Candidate reranking (K=200 -> K=50 -> K=10) via embeddings + section scoring
  2.7) SpanProposer -> evidence spans for each reranked candidate
  3) Deterministic context gate -> negation/history/rule-out/family/uncertainty
  4) LLM verifier -> evidence spans + MEAT + final supported ICD/HCC
  5) CMS mapping ICD->HCC + V28 hierarchy suppression
  6) RAF + HEDIS scoring
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# Lazy imports to avoid circular deps and allow partial usage
_engine = None


class RAEngine:
    """Orchestrates the full RA analysis pipeline."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        reference_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
        config: dict[str, Any] | None = None,
    ):
        self.model_dir = Path(model_dir) if model_dir else Path("models/ra_engine/hcc_predictor")
        self.reference_dir = Path(reference_dir) if reference_dir else Path("data/reference")
        self.cache_dir = Path(cache_dir) if cache_dir else Path("data/cache")
        self.config = config or {}

        self._cms_bundle = None
        self._hcc_predictor = None
        self._candidate_generator = None
        self._context_tagger = None
        self._llm_verifier = None
        self._hierarchy_suppressor = None
        self._raf_calculator = None
        self._hedis_extractor = None
        self._span_proposer = None
        self._reranker = None
        self._initialized = False

    def initialize(self) -> None:
        """Load all components. Fail fast on missing essentials."""
        logger.info("Initializing RA Engine...")

        # 1. Load CMS reference bundle
        from ra_engine.reference.cms_parser import load_bundle
        from ra_engine.reference.validators import validate_all

        self._cms_bundle = load_bundle(self.reference_dir)
        validation = validate_all(self._cms_bundle)
        if not validation.passed:
            logger.warning("CMS reference validation issues:\n%s", validation)

        # 2. Load hierarchy suppressor
        from ra_engine.hierarchy.v28 import V28HierarchySuppressor

        hierarchy_path = self.reference_dir / "v28_hcc_hierarchy.json"
        self._hierarchy_suppressor = V28HierarchySuppressor(hierarchy_path=hierarchy_path)

        # 3. Load context tagger
        from ra_engine.context.context_tagger import ContextTagger

        self._context_tagger = ContextTagger()

        # 4. Load ICD retrieval components
        from ra_engine.retrieval.candidate_gen import CandidateGenerator
        from ra_engine.retrieval.icd_catalog import ICDCatalog
        from ra_engine.retrieval.index import ICDIndex

        catalog = ICDCatalog()
        catalog.load_from_csv(
            icd_to_hcc_path=self.reference_dir / "v28_icd_to_hcc.csv",
            descriptions_path=self.reference_dir / "icd10_descriptions.csv",
        )
        index = ICDIndex(catalog)
        index.build()
        self._candidate_generator = CandidateGenerator(catalog, index, self._cms_bundle)

        # 5. Load LLM verifier
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            logger.error("OPENAI_API_KEY not set. LLM verifier will be unavailable.")
            self._llm_verifier = None
        else:
            from ra_engine.verifier.guardrails import Guardrails
            from ra_engine.verifier.llm_verifier import LLMVerifier

            self._llm_verifier = LLMVerifier(api_key=api_key, cache_dir=str(self.cache_dir))
            self._guardrails = Guardrails(self._context_tagger)

        # 6. Load RAF calculator
        from ra_engine.scoring.raf import RAFCalculator

        coeff_path = self.reference_dir / "v28_coefficients.json"
        self._raf_calculator = RAFCalculator(coeff_path)

        # 7. Load HEDIS extractor
        from ra_engine.hedis.extractor import HEDISExtractor

        self._hedis_extractor = HEDISExtractor()

        # 8. Try to load HCC predictor model (optional - may not be trained yet)
        try:
            from ra_engine.models.hcc_predictor import HCCPredictor

            if self.model_dir.exists():
                self._hcc_predictor = HCCPredictor.from_pretrained(str(self.model_dir))
                logger.info("Loaded HCC predictor from %s", self.model_dir)
            else:
                logger.warning("HCC predictor not found at %s. Using retrieval-only mode.", self.model_dir)
        except Exception as e:
            logger.warning("Could not load HCC predictor: %s. Using retrieval-only mode.", e)

        # 9. Load span proposer
        from ra_engine.retrieval.span_proposer import SpanProposer

        self._span_proposer = SpanProposer()

        # 10. Load candidate reranker
        from ra_engine.retrieval.reranker import CandidateReranker

        self._reranker = CandidateReranker()

        self._initialized = True
        logger.info("RA Engine initialized successfully.")

    def analyze(self, note_text: str) -> dict:
        """
        Analyze a medical document and return the strict JSON output contract.

        Returns dict matching RAEngineOutput schema with sections:
          A) icd_layer
          B) hcc_layer
          C) mapping_layer
          D) raf_layer
          E) hedis_layer
          F) audit_pack
        """
        if not self._initialized:
            self.initialize()

        from ra_engine.verifier.schemas import (
            AuditPack,
            ContextFlags,
            EvidenceSpan,
            HCCCandidate,
            HCCLayer,
            HEDISLayer,
            HierarchyExplanation,
            ICDHCCLink,
            ICDLayer,
            MappingLayer,
            MEATEvidence,
            RAEngineOutput,
            RAFLayer,
            SpecificityChoice,
            SupportedHCC,
            SupportedICD10,
        )

        note_hash = hashlib.sha256(note_text.encode()).hexdigest()[:16]
        logger.info("Analyzing note (hash=%s, len=%d)", note_hash, len(note_text))

        # ── Step 1: ML HCC prediction ──────────────────────────
        hcc_candidates: list[HCCCandidate] = []
        if self._hcc_predictor is not None:
            try:
                predictions = self._hcc_predictor.predict([note_text])[0]
                hcc_candidates = [
                    HCCCandidate(hcc=hcc, score=score)
                    for hcc, score in predictions
                ]
                logger.info("ML predicted %d HCC candidates", len(hcc_candidates))
            except Exception as e:
                logger.warning("HCC prediction failed: %s", e)

        # If no ML predictor, use retrieval-only mode with all payable HCCs
        if not hcc_candidates:
            logger.info("Using retrieval-only mode (no ML predictor)")
            # Use a lightweight keyword-based approach for initial HCC candidates
            hcc_candidates = self._keyword_hcc_candidates(note_text)

        # ── Step 2: ICD retrieval ──────────────────────────────
        candidate_icds = []
        if self._candidate_generator:
            hcc_with_scores = [(c.hcc, c.score) for c in hcc_candidates[:20]]
            candidate_icds = self._candidate_generator.generate_for_note(
                hcc_predictions=hcc_with_scores,
                note_text=note_text,
                top_k_per_hcc=20,  # Was 10, now 20 for reranking pipeline
            )
            logger.info("Retrieved %d ICD candidates", len(candidate_icds))

        # ── Step 2.5: Rerank candidates ──────────────────────────
        if self._reranker and len(candidate_icds) > 10:
            candidate_icds = self._reranker.rerank(
                candidates=candidate_icds,
                note_text=note_text,
                top_k=10,
            )
            logger.info("Reranked to %d ICD candidates", len(candidate_icds))

        # ── Step 2.7: Propose evidence spans ─────────────────────
        proposed_spans: dict[str, list] = {}
        if self._span_proposer and candidate_icds:
            span_candidates = []
            for c in candidate_icds:
                span_candidates.append({
                    "icd_code": c.icd_code,
                    "icd_description": c.description,
                })
            proposed_spans = self._span_proposer.propose_batch(
                note_text=note_text,
                candidates=span_candidates,
            )
            logger.info(
                "Proposed spans for %d candidates (%d total spans)",
                len(proposed_spans),
                sum(len(v) for v in proposed_spans.values()),
            )

        candidate_icd_codes = list({c.icd_code for c in candidate_icds})
        candidate_hcc_codes = list({c.hcc for c in hcc_candidates})

        # ── Step 3: LLM verification ──────────────────────────
        verified_icds = []
        if self._llm_verifier and candidate_icd_codes:
            try:
                llm_response = self._llm_verifier.verify(
                    note_text=note_text,
                    candidate_icd_codes=candidate_icd_codes,
                    candidate_hcc_codes=candidate_hcc_codes,
                )
                # Apply guardrails (context gate + schema enforcement)
                llm_response = self._guardrails.apply(note_text, llm_response)
                verified_icds = llm_response.verified_codes
                logger.info("LLM verified %d ICD codes", len(verified_icds))
            except Exception as e:
                logger.error("LLM verification failed: %s", e)

        # ── Step 4: Build ICD layer ────────────────────────────
        supported_icd10_list = []
        for v_icd in verified_icds:
            ctx = self._context_tagger.get_context_flags(
                note_text,
                v_icd.evidence_spans[0].start if v_icd.evidence_spans else 0,
                v_icd.evidence_spans[0].end if v_icd.evidence_spans else 0,
            ) if v_icd.evidence_spans else ContextFlags()

            exclusion = None
            if not v_icd.supported:
                exclusion = v_icd.reasoning or "Insufficient evidence"

            supported_icd10_list.append(SupportedICD10(
                code=v_icd.code,
                description=v_icd.description,
                supported=v_icd.supported,
                evidence_spans=v_icd.evidence_spans,
                context=ctx,
                meat=v_icd.meat,
                specificity_choice=v_icd.specificity_choice,
                confidence=v_icd.confidence,
                exclusion_reason=exclusion,
            ))

        icd_layer = ICDLayer(supported_icd10=supported_icd10_list)

        # ── Step 5: Map to HCC + hierarchy ─────────────────────
        # Collect supported ICDs and map to HCCs
        supported_codes = [s for s in supported_icd10_list if s.supported]
        icd_to_hcc_links = []
        raw_hcc_set: dict[str, list[str]] = {}  # hcc -> list of supporting ICDs

        for s_icd in supported_codes:
            normalized = s_icd.code.replace(".", "").upper()
            hccs = self._cms_bundle.get_hccs_for_icd(normalized) if self._cms_bundle else []
            for hcc in hccs:
                icd_to_hcc_links.append(ICDHCCLink(icd10=s_icd.code, hcc=hcc, source="cms"))
                if hcc not in raw_hcc_set:
                    raw_hcc_set[hcc] = []
                raw_hcc_set[hcc].append(s_icd.code)

        # Build supported HCCs raw
        supported_hccs_raw = []
        for hcc_code, supporting_icds in raw_hcc_set.items():
            # Aggregate evidence from supporting ICDs
            all_evidence = []
            all_meat = MEATEvidence()
            max_conf = 0.0
            for s_icd in supported_codes:
                if s_icd.code in supporting_icds:
                    all_evidence.extend(s_icd.evidence_spans)
                    all_meat.monitor.extend(s_icd.meat.monitor)
                    all_meat.evaluate.extend(s_icd.meat.evaluate)
                    all_meat.assess.extend(s_icd.meat.assess)
                    all_meat.treat.extend(s_icd.meat.treat)
                    max_conf = max(max_conf, s_icd.confidence)

            audit_risk = "low" if max_conf >= 0.8 else ("medium" if max_conf >= 0.5 else "high")

            supported_hccs_raw.append(SupportedHCC(
                hcc=hcc_code,
                supported=True,
                supporting_icd10=supporting_icds,
                evidence_spans=all_evidence,
                context=ContextFlags(),
                meat_summary=all_meat,
                confidence=max_conf,
                audit_risk=audit_risk,
            ))

        # Apply hierarchy suppression
        raw_hcc_codes = [h.hcc for h in supported_hccs_raw]
        payable_codes, hierarchy_explanations = [], []
        if self._hierarchy_suppressor and raw_hcc_codes:
            payable_codes, h_explanations = self._hierarchy_suppressor.suppress(raw_hcc_codes)
            hierarchy_explanations = [
                HierarchyExplanation(
                    suppressed_hcc=e.suppressed_hcc,
                    by_hcc=e.by_hcc,
                    group=e.group,
                ) for e in h_explanations
            ]
        else:
            payable_codes = raw_hcc_codes

        payable_hccs_final = [h for h in supported_hccs_raw if h.hcc in payable_codes]

        hcc_layer = HCCLayer(
            hcc_candidates_from_ml=hcc_candidates,
            supported_hccs_raw=supported_hccs_raw,
            payable_hccs_final=payable_hccs_final,
            hierarchy_explanations=hierarchy_explanations,
        )

        mapping_layer = MappingLayer(
            cms_version="PY2026_V28",
            icd_to_hcc_links=icd_to_hcc_links,
        )

        # ── Step 6: RAF ────────────────────────────────────────
        raf_layer = RAFLayer(coeff_source="missing", raf_supported_raw=0.0, raf_payable_final=0.0)
        if self._raf_calculator:
            try:
                raf_layer = self._raf_calculator.get_raf_layer(
                    supported_hccs_raw=raw_hcc_codes,
                    payable_hccs_final=payable_codes,
                )
            except Exception as e:
                logger.warning("RAF calculation failed: %s", e)

        # ── Step 7: HEDIS ──────────────────────────────────────
        hedis_layer = HEDISLayer()
        if self._hedis_extractor:
            try:
                all_icd_codes = [s.code for s in supported_icd10_list]
                hedis_layer = self._hedis_extractor.extract(note_text, all_icd_codes)
            except Exception as e:
                logger.warning("HEDIS extraction failed: %s", e)

        # ── Step 8: Audit pack ─────────────────────────────────
        total_icds = len(supported_icd10_list)
        supported_count = len([s for s in supported_icd10_list if s.supported])
        with_evidence = len([s for s in supported_icd10_list if s.evidence_spans])
        evidence_validity = with_evidence / max(total_icds, 1)

        unsupported_reasons: dict[str, int] = {}
        for s_icd in supported_icd10_list:
            if not s_icd.supported and s_icd.exclusion_reason:
                reason = s_icd.exclusion_reason
                unsupported_reasons[reason] = unsupported_reasons.get(reason, 0) + 1

        high_risk_flags = []
        for h in supported_hccs_raw:
            if h.audit_risk == "high":
                high_risk_flags.append(f"{h.hcc}: high audit risk (confidence={h.confidence:.2f})")

        audit_pack = AuditPack(
            evidence_validity_rate=evidence_validity,
            unsupported_reason_counts=unsupported_reasons,
            high_risk_flags=high_risk_flags,
            notes=(
                f"pipeline: ml_predict -> retrieval(k={len(candidate_icd_codes)}) "
                f"-> rerank -> span_propose({sum(len(v) for v in proposed_spans.values())} spans) "
                f"-> llm_verify -> hierarchy -> raf"
            ),
        )

        # ── Assemble final output ──────────────────────────────
        output = RAEngineOutput(
            icd_layer=icd_layer,
            hcc_layer=hcc_layer,
            mapping_layer=mapping_layer,
            raf_layer=raf_layer,
            hedis_layer=hedis_layer,
            audit_pack=audit_pack,
        )

        return output.model_dump()

    def _keyword_hcc_candidates(self, note_text: str) -> list:
        """Lightweight keyword-based HCC candidate generation when no ML model available."""
        from ra_engine.verifier.schemas import HCCCandidate

        text_lower = note_text.lower()
        candidates = []

        keyword_map = {
            "HCC37": ["diabetes", "diabetic", "a1c", "hba1c", "insulin", "metformin", "type 2 dm", "t2dm"],
            "HCC38": ["diabetes", "diabetic"],
            "HCC18": ["metastatic", "metastasis", "stage iv cancer"],
            "HCC17": ["metastatic to lung", "metastatic to liver", "metastatic to brain", "aml"],
            "HCC85": ["congestive heart failure", "chf", "heart failure", "ejection fraction", "systolic dysfunction"],
            "HCC96": ["copd", "chronic obstructive", "emphysema", "chronic bronchitis"],
            "HCC111": ["hemophilia"],
            "HCC48": ["morbid obesity", "bmi 40", "bmi 45", "bmi 50"],
            "HCC221": ["heart transplant"],
            "HCC222": ["heart failure", "chf", "systolic heart failure"],
            "HCC223": ["heart failure", "diastolic heart failure"],
            "HCC35": ["pancreas transplant"],
            "HCC36": ["diabetic ketoacidosis", "dka", "hyperosmolar"],
            "HCC125": ["severe dementia", "advanced dementia"],
            "HCC126": ["moderate dementia", "alzheimer"],
            "HCC127": ["dementia", "cognitive decline"],
            "HCC326": ["esrd", "end stage renal", "dialysis", "kidney transplant"],
            "HCC327": ["ckd stage 5", "chronic kidney disease stage 5"],
            "HCC328": ["ckd stage 4", "chronic kidney disease stage 4"],
            "HCC329": ["ckd stage 3", "chronic kidney disease stage 3"],
            "HCC1": ["hiv", "aids", "human immunodeficiency"],
            "HCC2": ["sepsis", "septicemia", "septic shock"],
            "HCC6": ["opportunistic infection"],
            "HCC62": ["liver transplant"],
            "HCC63": ["liver failure", "end-stage liver"],
            "HCC64": ["cirrhosis"],
            "HCC92": ["osteomyelitis", "necrotizing fasciitis"],
            "HCC93": ["rheumatoid arthritis"],
            "HCC94": ["lupus", "sle", "systemic lupus"],
            "HCC151": ["schizophrenia"],
            "HCC180": ["quadriplegia", "quadriplegic"],
            "HCC181": ["paraplegia", "paraplegic"],
            "HCC276": ["cystic fibrosis"],
        }

        for hcc, keywords in keyword_map.items():
            for kw in keywords:
                if kw in text_lower:
                    candidates.append(HCCCandidate(hcc=hcc, score=0.5))
                    break

        return candidates


def analyze(note_text: str, **kwargs) -> dict:
    """Convenience function: analyze a note and return strict JSON output."""
    global _engine
    if _engine is None:
        _engine = RAEngine(**kwargs)
    return _engine.analyze(note_text)
