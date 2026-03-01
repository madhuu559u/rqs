"""Pydantic schemas for CMS V28 reference artifacts."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ICDToHCCMapping(BaseModel):
    icd10_code: str
    cc_number: int
    hcc_code: str
    cc_label: str
    is_payment_hcc: bool


class HCCLabel(BaseModel):
    hcc_code: str
    description: str


class HierarchyPair(BaseModel):
    higher_hcc: str
    lower_hcc: str
    group_name: str


class HierarchyGroup(BaseModel):
    group_name: str
    ordered_hccs: list[str]
    description: str = "Higher suppresses lower"


class HCCCoefficient(BaseModel):
    hcc_code: str
    coefficient: float
    description: str = ""


class InteractionTerm(BaseModel):
    interaction_id: str
    hcc_a: str
    hcc_b: str
    coefficient: float = 0.0
    description: str = ""


class CMSReferenceBundle(BaseModel):
    """Complete parsed CMS V28 reference data."""
    version: str = "V28-PY2026"
    icd_to_hcc: list[ICDToHCCMapping] = Field(default_factory=list)
    hcc_labels: dict[str, str] = Field(default_factory=dict)
    hierarchy_groups: list[HierarchyGroup] = Field(default_factory=list)
    hierarchy_pairs: list[HierarchyPair] = Field(default_factory=list)
    coefficients: dict[str, HCCCoefficient] = Field(default_factory=dict)
    interactions: list[InteractionTerm] = Field(default_factory=list)
    payable_hccs: set[str] = Field(default_factory=set)
    icd_to_hcc_map: dict[str, list[str]] = Field(default_factory=dict)
    hcc_to_icd_map: dict[str, list[str]] = Field(default_factory=dict)

    class Config:
        arbitrary_types_allowed = True

    def get_hccs_for_icd(self, icd10: str) -> list[str]:
        normalized = icd10.replace(".", "").upper()
        return self.icd_to_hcc_map.get(normalized, [])

    def get_icds_for_hcc(self, hcc: str) -> list[str]:
        normalized = hcc.upper()
        if not normalized.startswith("HCC"):
            normalized = f"HCC{normalized}"
        return self.hcc_to_icd_map.get(normalized, [])

    def is_payable(self, hcc: str) -> bool:
        normalized = hcc.upper()
        if not normalized.startswith("HCC"):
            normalized = f"HCC{normalized}"
        return normalized in self.payable_hccs
