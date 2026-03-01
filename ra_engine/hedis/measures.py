"""HEDIS measure definitions with an extensible registry.

Provides a starter set of HEDIS (Healthcare Effectiveness Data and
Information Set) measures commonly relevant to risk adjustment and
value-based care.  New measures can be registered at runtime via
``register_measure()``.

Starter measures included:

    - **HEDIS_CDC_A1C** -- Comprehensive Diabetes Care: HbA1c Testing
    - **HEDIS_CDC_EYE** -- Comprehensive Diabetes Care: Eye Exam
    - **HEDIS_CBP** -- Controlling High Blood Pressure
    - **HEDIS_COL** -- Colorectal Cancer Screening
    - **HEDIS_BCS** -- Breast Cancer Screening
    - **HEDIS_SPC** -- Statin Therapy for Patients with Cardiovascular Disease

Usage::

    from ra_engine.hedis.measures import get_measure, list_measures

    measure = get_measure("HEDIS_CDC_A1C")
    print(measure.name)
    # -> "Comprehensive Diabetes Care - HbA1c Testing"
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


# ── Data classes ─────────────────────────────────────────────────────


@dataclass
class MeasureCriterion:
    """A single criterion for a HEDIS measure component.

    Parameters
    ----------
    criterion_type : str
        The type of criterion.  One of: ``"icd_code"``, ``"cpt_code"``,
        ``"lab_value"``, ``"medication"``, ``"age_range"``,
        ``"gender"``, ``"observation"``.
    codes : list[str]
        Relevant codes, patterns, or values for this criterion.
        For ``icd_code``, these are ICD-10 prefixes (e.g., ``"E11"``).
        For ``cpt_code``, these are CPT/HCPCS codes.
        For ``age_range``, use ``["45-75"]`` format.
        For ``gender``, use ``["F"]`` or ``["M"]``.
        For ``lab_value``, use descriptive keys (e.g., ``"HbA1c<9"``).
    description : str
        Human-readable description of this criterion.
    """

    criterion_type: str
    codes: list[str] = field(default_factory=list)
    description: str = ""

    def __post_init__(self) -> None:
        valid_types = {
            "icd_code",
            "cpt_code",
            "lab_value",
            "medication",
            "age_range",
            "gender",
            "observation",
        }
        if self.criterion_type not in valid_types:
            logger.warning(
                "MeasureCriterion type %r not in standard set %s",
                self.criterion_type,
                valid_types,
            )


@dataclass
class HEDISMeasureDefinition:
    """Complete definition of a HEDIS quality measure.

    Parameters
    ----------
    measure_id : str
        Unique identifier (e.g., ``"HEDIS_CDC_A1C"``).
    name : str
        Human-readable name.
    description : str
        Detailed description of the measure purpose.
    numerator_criteria : list[MeasureCriterion]
        Criteria that define the numerator (desired outcome).
    denominator_criteria : list[MeasureCriterion]
        Criteria that define the eligible population.
    exclusion_criteria : list[MeasureCriterion]
        Criteria that exclude patients from the measure.
    """

    measure_id: str = ""
    name: str = ""
    description: str = ""
    numerator_criteria: list[MeasureCriterion] = field(default_factory=list)
    denominator_criteria: list[MeasureCriterion] = field(default_factory=list)
    exclusion_criteria: list[MeasureCriterion] = field(default_factory=list)


# ── Starter measure definitions ─────────────────────────────────────

# Comprehensive Diabetes Care - HbA1c Testing
_CDC_A1C = HEDISMeasureDefinition(
    measure_id="HEDIS_CDC_A1C",
    name="Comprehensive Diabetes Care - HbA1c Testing",
    description=(
        "Percentage of members 18-75 years of age with diabetes (type 1 "
        "or type 2) who had a hemoglobin A1c (HbA1c) test performed "
        "during the measurement year."
    ),
    denominator_criteria=[
        MeasureCriterion(
            criterion_type="icd_code",
            codes=[
                "E10", "E10.1", "E10.2", "E10.3", "E10.4", "E10.5",
                "E10.6", "E10.8", "E10.9",
                "E11", "E11.0", "E11.1", "E11.2", "E11.3", "E11.4",
                "E11.5", "E11.6", "E11.8", "E11.9",
                "E13",
            ],
            description="Diabetes mellitus diagnosis (Type 1 or Type 2)",
        ),
        MeasureCriterion(
            criterion_type="age_range",
            codes=["18-75"],
            description="Patient age 18-75 years",
        ),
    ],
    numerator_criteria=[
        MeasureCriterion(
            criterion_type="cpt_code",
            codes=[
                "83036",  # HbA1c test
                "83037",  # HbA1c by device
                "3044F",  # Most recent HbA1c level < 7.0%
                "3045F",  # Most recent HbA1c level 7.0-9.0%
                "3046F",  # Most recent HbA1c level > 9.0%
            ],
            description="HbA1c laboratory test performed",
        ),
        MeasureCriterion(
            criterion_type="lab_value",
            codes=["HbA1c", "hemoglobin A1c", "glycated hemoglobin", "A1C"],
            description="HbA1c lab result documented in note",
        ),
    ],
    exclusion_criteria=[],
)

# Comprehensive Diabetes Care - Eye Exam
_CDC_EYE = HEDISMeasureDefinition(
    measure_id="HEDIS_CDC_EYE",
    name="Comprehensive Diabetes Care - Eye Exam",
    description=(
        "Percentage of members 18-75 years of age with diabetes who had "
        "a retinal or dilated eye exam by an eye care professional "
        "during the measurement year, or a negative retinal exam "
        "(no evidence of retinopathy) in the prior year."
    ),
    denominator_criteria=[
        MeasureCriterion(
            criterion_type="icd_code",
            codes=[
                "E10", "E10.1", "E10.2", "E10.3", "E10.4", "E10.5",
                "E10.6", "E10.8", "E10.9",
                "E11", "E11.0", "E11.1", "E11.2", "E11.3", "E11.4",
                "E11.5", "E11.6", "E11.8", "E11.9",
                "E13",
            ],
            description="Diabetes mellitus diagnosis (Type 1 or Type 2)",
        ),
        MeasureCriterion(
            criterion_type="age_range",
            codes=["18-75"],
            description="Patient age 18-75 years",
        ),
    ],
    numerator_criteria=[
        MeasureCriterion(
            criterion_type="cpt_code",
            codes=[
                "67028",  # Intravitreal injection
                "67030",  # Discission of vitreous strands
                "67031",  # Severing of vitreous strands
                "67036",  # Vitrectomy
                "67039",  # Laser treatment
                "67040",  # Laser treatment
                "67041",  # Injection subretinal pharmacologic
                "67042",  # Injection subretinal pharmacologic
                "67043",  # Injection subretinal pharmacologic
                "67101",  # Repair retinal detachment
                "67105",  # Repair retinal detachment
                "67107",  # Repair retinal detachment
                "67108",  # Repair retinal detachment
                "67110",  # Repair retinal detachment
                "67113",  # Repair retinal detachment
                "67121",  # Removal implant material
                "67141",  # Retinal detachment prophylaxis
                "67145",  # Retinal detachment prophylaxis
                "67208",  # Destruction retinal lesion
                "67210",  # Destruction retinal lesion
                "67218",  # Destruction retinal lesion
                "67220",  # Destruction choroidal lesion
                "67221",  # Destruction choroidal lesion
                "67227",  # Destruction retinopathy
                "67228",  # Destruction retinopathy
                "92002",  # Ophthalmological exam new patient
                "92004",  # Comprehensive ophthalmological exam new
                "92012",  # Ophthalmological exam established
                "92014",  # Comprehensive ophthalmological exam est
                "92018",  # Ophthalmological exam under anesthesia
                "92019",  # Ophthalmological exam under anesthesia
                "92134",  # Retinal imaging (OCT)
                "92201",  # Ophthalmoscopy extended
                "92202",  # Ophthalmoscopy extended
                "92227",  # Imaging of retina (remote)
                "92228",  # Imaging of retina (remote)
                "92230",  # Fluorescein angioscopy
                "92235",  # Fluorescein angiography
                "92240",  # ICG angiography
                "92250",  # Fundus photography
                "2022F",  # Dilated eye exam performed
                "2024F",  # Seven standard field photos documented
                "2026F",  # Eye imaging validated
                "3072F",  # Low risk for retinopathy
            ],
            description="Retinal or dilated eye exam by eye care professional",
        ),
        MeasureCriterion(
            criterion_type="observation",
            codes=[
                "dilated eye exam",
                "retinal exam",
                "fundoscopic exam",
                "fundus exam",
                "diabetic eye exam",
                "ophthalmology exam",
                "retinal screening",
            ],
            description="Evidence of eye exam documented in clinical note",
        ),
    ],
    exclusion_criteria=[],
)

# Controlling High Blood Pressure
_CBP = HEDISMeasureDefinition(
    measure_id="HEDIS_CBP",
    name="Controlling High Blood Pressure",
    description=(
        "Percentage of members 18-85 years of age who had a diagnosis "
        "of hypertension and whose blood pressure was adequately "
        "controlled (< 140/90 mmHg) during the measurement year."
    ),
    denominator_criteria=[
        MeasureCriterion(
            criterion_type="icd_code",
            codes=[
                "I10",   # Essential (primary) hypertension
                "I11",   # Hypertensive heart disease
                "I12",   # Hypertensive chronic kidney disease
                "I13",   # Hypertensive heart and chronic kidney disease
                "I15",   # Secondary hypertension
            ],
            description="Hypertension diagnosis",
        ),
        MeasureCriterion(
            criterion_type="age_range",
            codes=["18-85"],
            description="Patient age 18-85 years",
        ),
    ],
    numerator_criteria=[
        MeasureCriterion(
            criterion_type="observation",
            codes=[
                "BP < 140/90",
                "blood pressure controlled",
                "blood pressure within goal",
                "SBP < 140",
                "DBP < 90",
            ],
            description="Blood pressure adequately controlled (< 140/90 mmHg)",
        ),
        MeasureCriterion(
            criterion_type="cpt_code",
            codes=[
                "3074F",  # Most recent BP systolic < 130
                "3075F",  # Most recent BP systolic 130-139
                "3077F",  # Most recent BP diastolic < 80
                "3078F",  # Most recent BP diastolic 80-89
            ],
            description="BP measurement CPT codes",
        ),
    ],
    exclusion_criteria=[
        MeasureCriterion(
            criterion_type="icd_code",
            codes=[
                "N18.5",  # Chronic kidney disease, stage 5
                "N18.6",  # End stage renal disease
                "I12.0",  # Hypertensive CKD with stage 5 CKD or ESRD
                "I13.11", # Hypertensive heart and CKD without HF, stage 5 CKD or ESRD
                "I13.2",  # Hypertensive heart and CKD with HF and stage 5 CKD or ESRD
            ],
            description="ESRD or dialysis (excluded from standard BP target)",
        ),
        MeasureCriterion(
            criterion_type="age_range",
            codes=["86-999"],
            description="Age > 85 excluded",
        ),
    ],
)

# Colorectal Cancer Screening
_COL = HEDISMeasureDefinition(
    measure_id="HEDIS_COL",
    name="Colorectal Cancer Screening",
    description=(
        "Percentage of members 45-75 years of age who had appropriate "
        "screening for colorectal cancer (colonoscopy, FIT/FOBT, "
        "flexible sigmoidoscopy, CT colonography, or stool DNA test)."
    ),
    denominator_criteria=[
        MeasureCriterion(
            criterion_type="age_range",
            codes=["45-75"],
            description="Patient age 45-75 years",
        ),
    ],
    numerator_criteria=[
        MeasureCriterion(
            criterion_type="cpt_code",
            codes=[
                "44388",  # Colonoscopy through stoma
                "44389",  # Colonoscopy through stoma with biopsy
                "44390",  # Colonoscopy through stoma with FBR
                "44391",  # Colonoscopy through stoma with control of bleeding
                "44392",  # Colonoscopy through stoma with polypectomy
                "44394",  # Colonoscopy through stoma with ablation
                "44401",  # Colonoscopy through stoma with ablation
                "44402",  # Colonoscopy through stoma with endoscopic stent
                "44403",  # Colonoscopy through stoma with resection
                "44404",  # Colonoscopy through stoma with band ligation
                "44405",  # Colonoscopy through stoma with dilation
                "44406",  # Colonoscopy through stoma with endoscopic ultrasound
                "44407",  # Colonoscopy through stoma with decompression
                "44408",  # Colonoscopy through stoma with decompression
                "45378",  # Diagnostic colonoscopy
                "45380",  # Colonoscopy with biopsy
                "45381",  # Colonoscopy with directed submucosal injection
                "45382",  # Colonoscopy with control of bleeding
                "45384",  # Colonoscopy with removal of tumor
                "45385",  # Colonoscopy with polypectomy
                "45386",  # Colonoscopy with dilation
                "45388",  # Colonoscopy with ablation
                "45389",  # Colonoscopy with endoscopic stent
                "45390",  # Colonoscopy with resection
                "45391",  # Colonoscopy with endoscopic ultrasound
                "45392",  # Colonoscopy with band ligation
                "45393",  # Colonoscopy with decompression
                "45398",  # Colonoscopy with band ligation
                "82270",  # Fecal occult blood test (FOBT)
                "82274",  # Fecal immunochemical test (FIT)
                "81528",  # Stool DNA test (Cologuard)
                "74263",  # CT colonography
                "45330",  # Sigmoidoscopy diagnostic
                "45331",  # Sigmoidoscopy with biopsy
                "45332",  # Sigmoidoscopy with FBR
                "45333",  # Sigmoidoscopy with polypectomy
                "45334",  # Sigmoidoscopy with control of bleeding
                "45335",  # Sigmoidoscopy with directed submucosal injection
                "45337",  # Sigmoidoscopy with decompression
                "45338",  # Sigmoidoscopy with removal of tumor
                "45340",  # Sigmoidoscopy with dilation
                "45341",  # Sigmoidoscopy with endoscopic ultrasound
                "45342",  # Sigmoidoscopy with band ligation
                "45346",  # Sigmoidoscopy with ablation
                "45347",  # Sigmoidoscopy with stent
                "45349",  # Sigmoidoscopy with resection
                "45350",  # Sigmoidoscopy with band ligation
                "G0104",  # Colorectal cancer screening; flexible sigmoidoscopy
                "G0105",  # Colorectal cancer screening; colonoscopy high risk
                "G0121",  # Colorectal cancer screening; colonoscopy not high risk
                "G0328",  # Colorectal cancer screening; fecal-occult blood test
            ],
            description="Colonoscopy, FIT/FOBT, sigmoidoscopy, or CT colonography",
        ),
        MeasureCriterion(
            criterion_type="observation",
            codes=[
                "colonoscopy",
                "FIT",
                "FOBT",
                "fecal immunochemical",
                "fecal occult blood",
                "sigmoidoscopy",
                "CT colonography",
                "Cologuard",
                "stool DNA",
            ],
            description="Evidence of colorectal screening documented in note",
        ),
    ],
    exclusion_criteria=[
        MeasureCriterion(
            criterion_type="icd_code",
            codes=[
                "C18",   # Malignant neoplasm of colon
                "C19",   # Malignant neoplasm of rectosigmoid junction
                "C20",   # Malignant neoplasm of rectum
                "C21",   # Malignant neoplasm of anus
                "Z90.49", # Acquired absence of other parts of digestive tract
            ],
            description="History of colorectal cancer or total colectomy",
        ),
    ],
)

# Breast Cancer Screening
_BCS = HEDISMeasureDefinition(
    measure_id="HEDIS_BCS",
    name="Breast Cancer Screening",
    description=(
        "Percentage of women 50-74 years of age who had a mammogram to "
        "screen for breast cancer in the past two years."
    ),
    denominator_criteria=[
        MeasureCriterion(
            criterion_type="gender",
            codes=["F"],
            description="Female patients",
        ),
        MeasureCriterion(
            criterion_type="age_range",
            codes=["50-74"],
            description="Patient age 50-74 years",
        ),
    ],
    numerator_criteria=[
        MeasureCriterion(
            criterion_type="cpt_code",
            codes=[
                "77065",  # Diagnostic mammography unilateral
                "77066",  # Diagnostic mammography bilateral
                "77067",  # Screening mammography bilateral
                "77061",  # Breast tomosynthesis unilateral
                "77062",  # Breast tomosynthesis bilateral
                "77063",  # Screening breast tomosynthesis bilateral
                "G0202",  # Screening mammography bilateral (HCPCS)
                "G0204",  # Diagnostic mammography including CAD
                "G0206",  # Diagnostic mammography including CAD
            ],
            description="Mammogram performed",
        ),
        MeasureCriterion(
            criterion_type="observation",
            codes=[
                "mammogram",
                "mammography",
                "breast cancer screening",
                "screening mammogram",
                "diagnostic mammogram",
                "breast imaging",
                "tomosynthesis",
            ],
            description="Evidence of mammogram documented in clinical note",
        ),
    ],
    exclusion_criteria=[
        MeasureCriterion(
            criterion_type="icd_code",
            codes=[
                "Z90.1",   # Acquired absence of breast(s)
                "Z90.10",  # Acquired absence of unspecified breast
                "Z90.11",  # Acquired absence of right breast
                "Z90.12",  # Acquired absence of left breast
                "Z90.13",  # Acquired absence of bilateral breasts
            ],
            description="Bilateral mastectomy",
        ),
    ],
)

# Statin Therapy for Patients with Cardiovascular Disease (SPC)
_SPC = HEDISMeasureDefinition(
    measure_id="HEDIS_SPC",
    name="Statin Therapy for Patients with Cardiovascular Disease",
    description=(
        "Percentage of males 21-75 and females 40-75 years of age who were "
        "identified as having clinical atherosclerotic cardiovascular disease "
        "(ASCVD) and were dispensed or prescribed a statin medication during "
        "the measurement year."
    ),
    denominator_criteria=[
        MeasureCriterion(
            criterion_type="icd_code",
            codes=[
                # Angina pectoris
                "I20", "I20.0", "I20.1", "I20.8", "I20.9",
                # Acute myocardial infarction
                "I21",
                # Subsequent myocardial infarction
                "I22",
                # Other acute ischemic heart disease
                "I24",
                # Chronic ischemic heart disease
                "I25", "I25.1", "I25.10", "I25.11",
                # Cerebral infarction
                "I63",
                # Occlusion of precerebral arteries
                "I65",
                # Occlusion of cerebral arteries
                "I66",
                # Atherosclerosis
                "I70",
                # Peripheral vascular disease, unspecified
                "I73.9",
                # Presence of aortocoronary bypass graft
                "Z95.1",
                # Presence of coronary angioplasty implant and graft
                "Z95.5",
                # Coronary angioplasty status
                "Z98.61",
            ],
            description=(
                "Clinical ASCVD diagnosis (angina, MI, cerebral infarction, "
                "atherosclerosis, PVD, or coronary procedure history)"
            ),
        ),
        MeasureCriterion(
            criterion_type="age_range",
            codes=["21-75"],
            description="Patient age 21-75 years",
        ),
    ],
    numerator_criteria=[
        MeasureCriterion(
            criterion_type="medication",
            codes=[
                "atorvastatin",
                "rosuvastatin",
                "simvastatin",
                "pravastatin",
                "lovastatin",
                "fluvastatin",
                "pitavastatin",
                "ezetimibe/simvastatin",
                "amlodipine/atorvastatin",
            ],
            description="Statin medication dispensed or prescribed",
        ),
        MeasureCriterion(
            criterion_type="observation",
            codes=[
                "statin",
                "statin therapy",
                "lipid lowering",
                "cholesterol medication",
                "atorvastatin",
                "rosuvastatin",
                "simvastatin",
                "pravastatin",
                "lovastatin",
                "Lipitor",
                "Crestor",
                "Zocor",
            ],
            description="Evidence of statin therapy documented in clinical note",
        ),
    ],
    exclusion_criteria=[
        MeasureCriterion(
            criterion_type="icd_code",
            codes=[
                # Pregnancy (O00-O9A range)
                "O",
                # Rhabdomyolysis
                "M62.82",
                # Active liver disease
                "K70", "K71", "K72", "K73", "K74", "K75", "K76",
                # Adverse effect of antihyperlipidemic drugs
                "T46.6X5",
            ],
            description=(
                "Pregnancy, rhabdomyolysis, active liver disease, or adverse "
                "effect of statin/antihyperlipidemic drugs"
            ),
        ),
        MeasureCriterion(
            criterion_type="observation",
            codes=[
                "statin intolerance",
                "statin allergy",
                "myopathy from statin",
                "statin contraindicated",
            ],
            description=(
                "Documented statin intolerance, allergy, myopathy, or "
                "contraindication"
            ),
        ),
    ],
)


# ── Measure registry ────────────────────────────────────────────────

STARTER_MEASURES: dict[str, HEDISMeasureDefinition] = {
    "HEDIS_CDC_A1C": _CDC_A1C,
    "HEDIS_CDC_EYE": _CDC_EYE,
    "HEDIS_CBP": _CBP,
    "HEDIS_COL": _COL,
    "HEDIS_BCS": _BCS,
    "HEDIS_SPC": _SPC,
}

# Mutable registry initialized with starter measures.
# External code can add custom measures via register_measure().
_registry: dict[str, HEDISMeasureDefinition] = dict(STARTER_MEASURES)


def get_measure(measure_id: str) -> Optional[HEDISMeasureDefinition]:
    """Retrieve a HEDIS measure definition by its ID.

    Parameters
    ----------
    measure_id : str
        The measure identifier (e.g., ``"HEDIS_CDC_A1C"``).

    Returns
    -------
    HEDISMeasureDefinition | None
        The measure definition, or ``None`` if not found.
    """
    definition = _registry.get(measure_id)
    if definition is None:
        logger.warning("HEDIS measure %r not found in registry.", measure_id)
    return definition


def list_measures() -> list[str]:
    """Return a sorted list of all registered HEDIS measure IDs.

    Returns
    -------
    list[str]
        Sorted measure IDs.
    """
    return sorted(_registry.keys())


def register_measure(definition: HEDISMeasureDefinition) -> None:
    """Register a new or updated HEDIS measure definition.

    Parameters
    ----------
    definition : HEDISMeasureDefinition
        The measure to register.  If a measure with the same
        ``measure_id`` already exists, it will be overwritten.

    Raises
    ------
    ValueError
        If the definition has an empty ``measure_id``.
    """
    if not definition.measure_id:
        raise ValueError("Cannot register a measure with an empty measure_id.")

    if definition.measure_id in _registry:
        logger.info(
            "Overwriting existing HEDIS measure %r.", definition.measure_id
        )
    else:
        logger.info("Registering new HEDIS measure %r.", definition.measure_id)

    _registry[definition.measure_id] = definition
