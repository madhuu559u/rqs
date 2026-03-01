"""Pydantic schemas for the strict output contract."""

from __future__ import annotations

from pydantic import BaseModel, Field


# ── Evidence ──────────────────────────────────────────────────

class EvidenceSpan(BaseModel):
    start: int
    end: int
    text: str
    section: str = ""


class ContextFlags(BaseModel):
    negated: bool = False
    historical: bool = False
    hypothetical: bool = False
    family: bool = False
    uncertain: bool = False


class MEATEvidence(BaseModel):
    monitor: list[str] = Field(default_factory=list)
    evaluate: list[str] = Field(default_factory=list)
    assess: list[str] = Field(default_factory=list)
    treat: list[str] = Field(default_factory=list)


class SpecificityChoice(BaseModel):
    chosen_over: list[str] = Field(default_factory=list)
    why: str = ""


# ── A) ICD Layer ─────────────────────────────────────────────

class SupportedICD10(BaseModel):
    code: str
    description: str = ""
    supported: bool = False
    evidence_spans: list[EvidenceSpan] = Field(default_factory=list)
    context: ContextFlags = Field(default_factory=ContextFlags)
    meat: MEATEvidence = Field(default_factory=MEATEvidence)
    specificity_choice: SpecificityChoice = Field(default_factory=SpecificityChoice)
    confidence: float = 0.0
    exclusion_reason: str | None = None


class ICDLayer(BaseModel):
    supported_icd10: list[SupportedICD10] = Field(default_factory=list)


# ── B) HCC Layer ─────────────────────────────────────────────

class HCCCandidate(BaseModel):
    hcc: str
    score: float


class SupportedHCC(BaseModel):
    hcc: str
    supported: bool = False
    supporting_icd10: list[str] = Field(default_factory=list)
    evidence_spans: list[EvidenceSpan] = Field(default_factory=list)
    context: ContextFlags = Field(default_factory=ContextFlags)
    meat_summary: MEATEvidence = Field(default_factory=MEATEvidence)
    confidence: float = 0.0
    audit_risk: str = "medium"  # low|medium|high


class HierarchyExplanation(BaseModel):
    suppressed_hcc: str
    by_hcc: str
    group: str


class HCCLayer(BaseModel):
    hcc_candidates_from_ml: list[HCCCandidate] = Field(default_factory=list)
    supported_hccs_raw: list[SupportedHCC] = Field(default_factory=list)
    payable_hccs_final: list[SupportedHCC] = Field(default_factory=list)
    hierarchy_explanations: list[HierarchyExplanation] = Field(default_factory=list)


# ── C) Mapping Layer ─────────────────────────────────────────

class ICDHCCLink(BaseModel):
    icd10: str
    hcc: str
    source: str = "cms"


class MappingLayer(BaseModel):
    cms_version: str = "PY2026_V28"
    icd_to_hcc_links: list[ICDHCCLink] = Field(default_factory=list)


# ── D) RAF Layer ─────────────────────────────────────────────

class RAFLayer(BaseModel):
    coeff_source: str = "cms"  # cms|missing
    raf_supported_raw: float = 0.0
    raf_payable_final: float = 0.0


# ── E) HEDIS Layer ───────────────────────────────────────────

class HEDISRequiredElements(BaseModel):
    numerator: list[str] = Field(default_factory=list)
    denominator: list[str] = Field(default_factory=list)
    exclusions: list[str] = Field(default_factory=list)


class HEDISMeasure(BaseModel):
    measure_id: str
    status: str = "unknown"  # met|not_met|excluded|unknown
    evidence: list[EvidenceSpan] = Field(default_factory=list)
    required_elements: HEDISRequiredElements = Field(default_factory=HEDISRequiredElements)
    confidence: float = 0.0


class HEDISLayer(BaseModel):
    measures: list[HEDISMeasure] = Field(default_factory=list)


# ── F) Audit Pack ────────────────────────────────────────────

class AuditPack(BaseModel):
    evidence_validity_rate: float = 0.0
    unsupported_reason_counts: dict[str, int] = Field(default_factory=dict)
    high_risk_flags: list[str] = Field(default_factory=list)
    notes: str = "structured only, no hallucinated claims"


# ── Full Output ──────────────────────────────────────────────

class RAEngineOutput(BaseModel):
    """Complete output contract for the RA Engine."""
    icd_layer: ICDLayer = Field(default_factory=ICDLayer)
    hcc_layer: HCCLayer = Field(default_factory=HCCLayer)
    mapping_layer: MappingLayer = Field(default_factory=MappingLayer)
    raf_layer: RAFLayer = Field(default_factory=RAFLayer)
    hedis_layer: HEDISLayer = Field(default_factory=HEDISLayer)
    audit_pack: AuditPack = Field(default_factory=AuditPack)


# ── Verifier-specific schemas ────────────────────────────────

class LLMVerifierRequest(BaseModel):
    note_text: str
    candidate_icd_codes: list[str]
    candidate_hcc_codes: list[str]
    note_hash: str = ""


class LLMVerifiedICD(BaseModel):
    code: str
    description: str = ""
    supported: bool = False
    evidence_spans: list[EvidenceSpan] = Field(default_factory=list)
    meat: MEATEvidence = Field(default_factory=MEATEvidence)
    specificity_choice: SpecificityChoice = Field(default_factory=SpecificityChoice)
    confidence: float = 0.0
    reasoning: str = ""
    exclusion_reason: str | None = None
    audit_risk: str = "medium"  # low|medium|high


class LLMVerifierResponse(BaseModel):
    verified_codes: list[LLMVerifiedICD] = Field(default_factory=list)
    model_used: str = ""
    cached: bool = False
