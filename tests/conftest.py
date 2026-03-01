"""Shared fixtures for CMS-HCC V28 training data pipeline tests.

Provides reusable test data structures that mirror the production schema
without requiring external files, network access, or API keys.
"""

import json
from pathlib import Path

import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Label space fixture -- small but structurally complete
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_label_space():
    """A minimal label-space dict with 8 codes across 4 HCCs.

    Covers diabetes (HCC 37, 38), heart failure (HCC 222, 225),
    COPD (HCC 280), and CKD (HCC 329).  Includes dropped V24 codes
    and new V28 codes for transition-analysis tests.
    """
    return {
        "version": "CMS-HCC-V28-PY2026",
        "generated_at": "2026-01-15T00:00:00+00:00",
        "total_ra_codes": 8,
        "total_payment_hccs": 4,
        "codes": {
            "E11.65": {
                "description": "Type 2 diabetes mellitus with hyperglycemia",
                "long_description": "Type 2 diabetes mellitus with hyperglycemia",
                "hcc_code": "HCC 37",
                "hcc_description": "Diabetes with Chronic Complications",
                "coefficient_community_nondual_aged": 0.302,
                "is_chronic": True,
                "category": "E11",
                "common_comorbidities": [],
            },
            "E11.9": {
                "description": "Type 2 diabetes mellitus without complications",
                "long_description": "Type 2 diabetes mellitus without complications",
                "hcc_code": "HCC 38",
                "hcc_description": "Diabetes without Complication",
                "coefficient_community_nondual_aged": 0.302,
                "is_chronic": True,
                "category": "E11",
                "common_comorbidities": [],
            },
            "E11.21": {
                "description": "Type 2 diabetes mellitus with diabetic nephropathy",
                "long_description": "Type 2 diabetes mellitus with diabetic nephropathy",
                "hcc_code": "HCC 37",
                "hcc_description": "Diabetes with Chronic Complications",
                "coefficient_community_nondual_aged": 0.302,
                "is_chronic": True,
                "category": "E11",
                "common_comorbidities": [],
            },
            "I50.22": {
                "description": "Chronic systolic (congestive) heart failure",
                "long_description": "Chronic systolic (congestive) heart failure",
                "hcc_code": "HCC 222",
                "hcc_description": "Heart Failure, High Severity",
                "coefficient_community_nondual_aged": 0.455,
                "is_chronic": True,
                "category": "I50",
                "common_comorbidities": [],
            },
            "I50.32": {
                "description": "Chronic diastolic (congestive) heart failure",
                "long_description": "Chronic diastolic (congestive) heart failure",
                "hcc_code": "HCC 225",
                "hcc_description": "Heart Failure, Low Severity",
                "coefficient_community_nondual_aged": 0.331,
                "is_chronic": True,
                "category": "I50",
                "common_comorbidities": [],
            },
            "J44.1": {
                "description": "Chronic obstructive pulmonary disease with acute exacerbation",
                "long_description": "Chronic obstructive pulmonary disease with (acute) exacerbation",
                "hcc_code": "HCC 280",
                "hcc_description": "COPD",
                "coefficient_community_nondual_aged": 0.335,
                "is_chronic": True,
                "category": "J44",
                "common_comorbidities": [],
            },
            "J45.50": {
                "description": "Severe persistent asthma, uncomplicated",
                "long_description": "Severe persistent asthma, uncomplicated",
                "hcc_code": "HCC 280",
                "hcc_description": "COPD",
                "coefficient_community_nondual_aged": 0.335,
                "is_chronic": True,
                "category": "J45",
                "common_comorbidities": [],
            },
            "N18.4": {
                "description": "Chronic kidney disease, stage 4 (severe)",
                "long_description": "Chronic kidney disease, stage 4 (severe)",
                "hcc_code": "HCC 329",
                "hcc_description": "Chronic Kidney Disease, Stage 4",
                "coefficient_community_nondual_aged": 0.289,
                "is_chronic": True,
                "category": "N18",
                "common_comorbidities": [],
            },
        },
        "hcc_groups": {
            "HCC 37": {
                "description": "Diabetes with Chronic Complications",
                "icd10_codes": ["E11.21", "E11.65"],
                "code_count": 2,
                "hierarchy_parent": None,
                "hierarchy_children": ["HCC 38"],
            },
            "HCC 38": {
                "description": "Diabetes without Complication",
                "icd10_codes": ["E11.9"],
                "code_count": 1,
                "hierarchy_parent": "HCC 37",
                "hierarchy_children": [],
            },
            "HCC 222": {
                "description": "Heart Failure, High Severity",
                "icd10_codes": ["I50.22"],
                "code_count": 1,
                "hierarchy_parent": None,
                "hierarchy_children": ["HCC 225"],
            },
            "HCC 225": {
                "description": "Heart Failure, Low Severity",
                "icd10_codes": ["I50.32"],
                "code_count": 1,
                "hierarchy_parent": "HCC 222",
                "hierarchy_children": [],
            },
            "HCC 280": {
                "description": "COPD",
                "icd10_codes": ["J44.1", "J45.50"],
                "code_count": 2,
                "hierarchy_parent": None,
                "hierarchy_children": [],
            },
            "HCC 329": {
                "description": "Chronic Kidney Disease, Stage 4",
                "icd10_codes": ["N18.4"],
                "code_count": 1,
                "hierarchy_parent": None,
                "hierarchy_children": [],
            },
        },
        "dropped_v24_codes": ["E11.9", "Z68.41", "Z68.42"],
        "new_v28_codes": ["J45.50"],
    }


# ---------------------------------------------------------------------------
# Hierarchy fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_hierarchy_df():
    """DataFrame of hierarchy suppression pairs.

    Contains three families:
      - Diabetes:      HCC 37 > HCC 38
      - Heart failure: HCC 222 > HCC 223 > HCC 225  (multi-level)
      - Lung disease:  HCC 276 > HCC 280
    """
    return pd.DataFrame(
        {
            "parent_hcc": [
                "HCC 37",
                "HCC 222",
                "HCC 223",
                "HCC 276",
            ],
            "child_hcc": [
                "HCC 38",
                "HCC 223",
                "HCC 225",
                "HCC 280",
            ],
        }
    )


# ---------------------------------------------------------------------------
# Training examples fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_examples():
    """A list of 15 training examples mixing positive, negative, and edge cases.

    Covers:
      - Positive examples with correct MEAT documentation
      - Negative examples (dropped V28, ruled-out, bare list)
      - Multi-label examples
      - Examples with varying text quality
    """
    return [
        # -- Positive examples ------------------------------------------------
        {
            "id": "syn_E11.65_0_abc12345",
            "text": "Patient with poorly controlled type 2 diabetes. A1C 8.2%, increased metformin to 1000mg BID. Will recheck in 3 months.",
            "icd10_code": "E11.65",
            "icd10_codes": ["E11.65"],
            "hcc_code": "HCC 37",
            "hcc_codes": ["HCC 37"],
            "hcc_coefficients": {"HCC 37": 0.302},
            "is_positive": True,
            "is_risk_adjustable": True,
            "label": 1,
            "meat_elements": ["M", "E", "T"],
            "note_style": "assessment",
            "source": "synthetic_positive",
            "v28_validated": True,
        },
        {
            "id": "syn_I50.22_0_def67890",
            "text": "Chronic systolic heart failure, NYHA Class III. BNP elevated at 850. Continue lisinopril 20mg daily, BP stable at 128/78.",
            "icd10_code": "I50.22",
            "icd10_codes": ["I50.22"],
            "hcc_code": "HCC 222",
            "hcc_codes": ["HCC 222"],
            "hcc_coefficients": {"HCC 222": 0.455},
            "is_positive": True,
            "is_risk_adjustable": True,
            "label": 1,
            "meat_elements": ["M", "E", "T"],
            "note_style": "soap",
            "source": "synthetic_positive",
            "v28_validated": True,
        },
        {
            "id": "syn_J44.1_0_ghi11111",
            "text": "COPD exacerbation with increased dyspnea. PFTs ordered. Started prednisone taper 40mg daily for 5 days. Discussed action plan.",
            "icd10_code": "J44.1",
            "icd10_codes": ["J44.1"],
            "hcc_code": "HCC 280",
            "hcc_codes": ["HCC 280"],
            "hcc_coefficients": {"HCC 280": 0.335},
            "is_positive": True,
            "is_risk_adjustable": True,
            "label": 1,
            "meat_elements": ["M", "E", "A", "T"],
            "note_style": "chart_note",
            "source": "synthetic_positive",
            "v28_validated": True,
        },
        {
            "id": "syn_N18.4_0_jkl22222",
            "text": "CKD Stage 4. eGFR 22. Creatinine 3.1. Referred to nephrology for transplant evaluation. Continue current medications.",
            "icd10_code": "N18.4",
            "icd10_codes": ["N18.4"],
            "hcc_code": "HCC 329",
            "hcc_codes": ["HCC 329"],
            "hcc_coefficients": {"HCC 329": 0.289},
            "is_positive": True,
            "is_risk_adjustable": True,
            "label": 1,
            "meat_elements": ["E", "A", "T"],
            "note_style": "assessment",
            "source": "synthetic_positive",
            "v28_validated": True,
        },
        {
            "id": "syn_E11.21_0_mno33333",
            "text": "Type 2 DM with nephropathy. A1C 7.8. eGFR declining, now 35. Increased insulin glargine to 30 units. Monitoring renal function.",
            "icd10_code": "E11.21",
            "icd10_codes": ["E11.21"],
            "hcc_code": "HCC 37",
            "hcc_codes": ["HCC 37"],
            "hcc_coefficients": {"HCC 37": 0.302},
            "is_positive": True,
            "is_risk_adjustable": True,
            "label": 1,
            "meat_elements": ["M", "E", "T"],
            "note_style": "soap",
            "source": "synthetic_positive",
            "v28_validated": True,
        },
        {
            "id": "syn_I50.32_0_pqr44444",
            "text": "Chronic diastolic heart failure. Echo shows preserved EF of 55%. Patient reports stable exercise tolerance. Continue current regimen.",
            "icd10_code": "I50.32",
            "icd10_codes": ["I50.32"],
            "hcc_code": "HCC 225",
            "hcc_codes": ["HCC 225"],
            "hcc_coefficients": {"HCC 225": 0.331},
            "is_positive": True,
            "is_risk_adjustable": True,
            "label": 1,
            "meat_elements": ["M", "E"],
            "note_style": "discharge",
            "source": "synthetic_positive",
            "v28_validated": True,
        },
        {
            "id": "syn_J45.50_0_stu55555",
            "text": "Severe persistent asthma. PFTs show FEV1 55% predicted. Continue fluticasone/salmeterol 500/50 BID. Follow up in 4 weeks.",
            "icd10_code": "J45.50",
            "icd10_codes": ["J45.50"],
            "hcc_code": "HCC 280",
            "hcc_codes": ["HCC 280"],
            "hcc_coefficients": {"HCC 280": 0.335},
            "is_positive": True,
            "is_risk_adjustable": True,
            "label": 1,
            "meat_elements": ["E", "T"],
            "note_style": "chart_note",
            "source": "synthetic_positive",
            "v28_validated": True,
        },
        # -- Multi-label positive example
        {
            "id": "syn_E11.65_1_vwx66666",
            "text": "Patient with T2DM and CKD Stage 4. A1C 9.1, eGFR 20. Increased metformin, referred to nephrology. Discussed dietary changes.",
            "icd10_code": "E11.65",
            "icd10_codes": ["E11.65", "N18.4"],
            "hcc_code": "HCC 37",
            "hcc_codes": ["HCC 37", "HCC 329"],
            "hcc_coefficients": {"HCC 37": 0.302, "HCC 329": 0.289},
            "is_positive": True,
            "is_risk_adjustable": True,
            "label": 1,
            "meat_elements": ["M", "E", "A", "T"],
            "note_style": "soap",
            "source": "synthetic_positive",
            "v28_validated": True,
        },
        # -- Negative examples ------------------------------------------------
        {
            "id": "neg_E11.9_0_aaa11111",
            "text": "Diabetes per problem list. No current management documented. Patient declined follow-up labs.",
            "icd10_code": "E11.9",
            "icd10_codes": ["E11.9"],
            "hcc_code": "",
            "hcc_codes": [],
            "hcc_coefficients": {},
            "is_positive": False,
            "is_risk_adjustable": False,
            "label": 0,
            "negative_type": "dropped_v28",
            "source": "synthetic_negative",
            "v28_validated": True,
        },
        {
            "id": "neg_I50.22_0_bbb22222",
            "text": "Ruled out CHF, EF normal on echo at 62%. No peripheral edema. Dyspnea attributed to deconditioning.",
            "icd10_code": "I50.22",
            "icd10_codes": ["I50.22"],
            "hcc_code": "",
            "hcc_codes": [],
            "hcc_coefficients": {},
            "is_positive": False,
            "is_risk_adjustable": False,
            "label": 0,
            "negative_type": "ruled_out",
            "source": "synthetic_negative",
            "v28_validated": True,
        },
        {
            "id": "neg_J44.1_0_ccc33333",
            "text": "History of COPD noted. Patient denies current respiratory symptoms. No medications for COPD currently.",
            "icd10_code": "J44.1",
            "icd10_codes": ["J44.1"],
            "hcc_code": "",
            "hcc_codes": [],
            "hcc_coefficients": {},
            "is_positive": False,
            "is_risk_adjustable": False,
            "label": 0,
            "negative_type": "no_meat",
            "source": "synthetic_negative",
            "v28_validated": True,
        },
        {
            "id": "neg_bare_0_ddd44444",
            "text": "Problem list: Type 2 diabetes, hypertension, hyperlipidemia.",
            "icd10_code": "E11.65",
            "icd10_codes": ["E11.65"],
            "hcc_code": "",
            "hcc_codes": [],
            "hcc_coefficients": {},
            "is_positive": False,
            "is_risk_adjustable": False,
            "label": 0,
            "negative_type": "bare_list",
            "source": "synthetic_negative",
            "v28_validated": True,
        },
        # -- Duplicate-pair for dedup testing
        {
            "id": "syn_E11.65_2_eee55555",
            "text": "Patient with poorly controlled type 2 diabetes. A1C 8.2%, increased metformin to 1000mg BID. Will recheck in 3 months.",
            "icd10_code": "E11.65",
            "icd10_codes": ["E11.65"],
            "hcc_code": "HCC 37",
            "hcc_codes": ["HCC 37"],
            "hcc_coefficients": {"HCC 37": 0.302},
            "is_positive": True,
            "is_risk_adjustable": True,
            "label": 1,
            "meat_elements": ["M", "E", "T"],
            "note_style": "assessment",
            "source": "synthetic_positive",
            "v28_validated": True,
        },
        # -- Near-duplicate (slight word change)
        {
            "id": "syn_E11.65_3_fff66666",
            "text": "Patient with poorly controlled type 2 diabetes. A1C 8.3%, increased metformin to 1000mg BID. Will recheck in 3 months.",
            "icd10_code": "E11.65",
            "icd10_codes": ["E11.65"],
            "hcc_code": "HCC 37",
            "hcc_codes": ["HCC 37"],
            "hcc_coefficients": {"HCC 37": 0.302},
            "is_positive": True,
            "is_risk_adjustable": True,
            "label": 1,
            "meat_elements": ["M", "E", "T"],
            "note_style": "assessment",
            "source": "synthetic_positive",
            "v28_validated": True,
        },
        # -- Clearly dissimilar example
        {
            "id": "syn_N18.4_1_ggg77777",
            "text": "End-stage renal disease evaluation. Dialysis access placed last week. Albumin 2.8, phosphorus elevated. Discussed transplant listing.",
            "icd10_code": "N18.4",
            "icd10_codes": ["N18.4"],
            "hcc_code": "HCC 329",
            "hcc_codes": ["HCC 329"],
            "hcc_coefficients": {"HCC 329": 0.289},
            "is_positive": True,
            "is_risk_adjustable": True,
            "label": 1,
            "meat_elements": ["E", "A", "T"],
            "note_style": "discharge",
            "source": "synthetic_positive",
            "v28_validated": True,
        },
    ]


# ---------------------------------------------------------------------------
# Pipeline config fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_config():
    """A minimal pipeline configuration dict."""
    return {
        "version": "1.0.0",
        "model_version": "CMS-HCC-V28-PY2026",
        "paths": {
            "reference_dir": "data/reference",
            "mimic_dir": "data/mimic",
            "intermediate_dir": "data/intermediate",
            "output_dir": "data/output",
        },
        "synthetic": {
            "model": "gpt-4o-mini",
            "temperature": 0.8,
            "max_tokens": 2000,
            "batch_size": 10,
            "style_distribution": {
                "assessment": 0.35,
                "soap": 0.30,
                "discharge": 0.20,
                "chart_note": 0.15,
            },
        },
        "validation": {
            "min_text_length": 20,
            "max_text_length": 500,
            "dedup_similarity_threshold": 0.85,
        },
        "assembly": {
            "split_ratios": {"train": 0.80, "val": 0.10, "test": 0.10},
            "mimic_to_test_only": True,
        },
    }


# ---------------------------------------------------------------------------
# Temporary data directory fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_data_dir(tmp_path):
    """Create a temporary directory tree mirroring the project data layout.

    Returns
    -------
    Path
        Root of the temporary directory.  Sub-directories ``reference``,
        ``intermediate``, and ``output`` are pre-created.
    """
    (tmp_path / "reference").mkdir()
    (tmp_path / "intermediate").mkdir()
    (tmp_path / "output").mkdir()
    return tmp_path


# ---------------------------------------------------------------------------
# CMS reference CSV fixtures (written to tmp files)
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_cms_crosswalk_csv(tmp_data_dir):
    """Write a small v28_icd_to_hcc.csv and return its path."""
    csv_content = (
        "icd10_code,hcc_code,is_payment_hcc,hcc_description\n"
        "E11.65,HCC 37,True,Diabetes with Chronic Complications\n"
        "E11.9,HCC 38,True,Diabetes without Complication\n"
        "E11.21,HCC 37,True,Diabetes with Chronic Complications\n"
        "I50.22,HCC 222,True,Heart Failure High Severity\n"
        "I50.32,HCC 225,True,Heart Failure Low Severity\n"
        "J44.1,HCC 280,True,COPD\n"
        "J45.50,HCC 280,True,COPD\n"
        "N18.4,HCC 329,True,CKD Stage 4\n"
        "Z00.00,HCC 999,False,General Exam Not Payment\n"
    )
    path = tmp_data_dir / "reference" / "v28_icd_to_hcc.csv"
    path.write_text(csv_content, encoding="utf-8")
    return path


@pytest.fixture
def sample_icd10_descriptions_csv(tmp_data_dir):
    """Write a small icd10_descriptions.csv and return its path."""
    csv_content = (
        "icd10_code,description,long_description,is_chronic\n"
        "E11.65,Type 2 diabetes mellitus with hyperglycemia,Type 2 diabetes mellitus with hyperglycemia,True\n"
        "E11.9,Type 2 diabetes mellitus without complications,Type 2 diabetes mellitus without complications,True\n"
        "E11.21,Type 2 DM with diabetic nephropathy,Type 2 diabetes mellitus with diabetic nephropathy,True\n"
        "I50.22,Chronic systolic heart failure,Chronic systolic (congestive) heart failure,True\n"
        "I50.32,Chronic diastolic heart failure,Chronic diastolic (congestive) heart failure,True\n"
        "J44.1,COPD with acute exacerbation,Chronic obstructive pulmonary disease with acute exacerbation,True\n"
        "J45.50,Severe persistent asthma uncomplicated,Severe persistent asthma uncomplicated,True\n"
        "N18.4,Chronic kidney disease stage 4,Chronic kidney disease stage 4 (severe),True\n"
    )
    path = tmp_data_dir / "reference" / "icd10_descriptions.csv"
    path.write_text(csv_content, encoding="utf-8")
    return path


@pytest.fixture
def sample_coefficients_csv(tmp_data_dir):
    """Write a small v28_coefficients.csv and return its path."""
    csv_content = (
        "hcc_code,coefficient_community_nondual_aged,hcc_description\n"
        "HCC 37,0.302,Diabetes with Chronic Complications\n"
        "HCC 38,0.302,Diabetes without Complication\n"
        "HCC 222,0.455,Heart Failure High Severity\n"
        "HCC 225,0.331,Heart Failure Low Severity\n"
        "HCC 280,0.335,COPD\n"
        "HCC 329,0.289,CKD Stage 4\n"
    )
    path = tmp_data_dir / "reference" / "v28_coefficients.csv"
    path.write_text(csv_content, encoding="utf-8")
    return path


@pytest.fixture
def sample_hierarchies_csv(tmp_data_dir):
    """Write a small v28_hierarchies.csv and return its path."""
    csv_content = (
        "hcc_code,parent_hcc,child_hcc\n"
        "HCC 37,HCC 37,HCC 38\n"
        "HCC 222,HCC 222,HCC 225\n"
    )
    path = tmp_data_dir / "reference" / "v28_hierarchies.csv"
    path.write_text(csv_content, encoding="utf-8")
    return path


@pytest.fixture
def populated_reference_dir(
    sample_cms_crosswalk_csv,
    sample_icd10_descriptions_csv,
    sample_coefficients_csv,
    sample_hierarchies_csv,
    tmp_data_dir,
):
    """Return the reference directory path after all sample CSVs are written."""
    return tmp_data_dir / "reference"
