"""Deterministic evidence span proposer for ICD/HCC candidate verification.

Runs BEFORE the LLM verifier to propose candidate evidence spans (with
character offsets) for each ICD/HCC candidate.  The LLM verifier is then
constrained to select among proposed spans or return ``supported=false`` --
this module defines the universe of allowable evidence.

Pipeline position::

    ICD retrieval -> **SpanProposer** -> LLM verifier (constrained) -> guardrails

Evidence discovery strategy per ICD candidate:
  1. **Section detection** -- parse the clinical note into typed sections
     (Chief Complaint, HPI, Assessment/Plan, Problem List, etc.)
  2. **ICD description matching** -- fuzzy token-overlap match between the
     ICD-10 description and note text, with medical abbreviation expansion.
  3. **Regex templates** -- condition-family-specific patterns (diabetes,
     CHF, CKD, COPD, cancer, etc.) keyed by ICD code prefix.
  4. **Synonym / abbreviation matching** -- expand medical abbreviations
     in both the note and the ICD description to maximise recall.

Each proposed span carries:
  - Character offsets ``(start, end)`` so ``note_text[start:end]`` reproduces
    the evidence verbatim.
  - The section it was found in (e.g. ``"Assessment/Plan"``).
  - A relevance score in ``[0.0, 1.0]`` with boosts for high-value sections
    (Assessment/Plan, Problem List, Dx List).

Typical usage::

    from ra_engine.retrieval.span_proposer import SpanProposer

    proposer = SpanProposer()
    spans = proposer.propose(note_text, "E11.65", "Type 2 diabetes mellitus with hyperglycemia")
    batch  = proposer.propose_batch(note_text, [
        {"icd_code": "E11.65", "icd_description": "Type 2 diabetes ..."},
        {"icd_code": "I50.22", "icd_description": "Chronic systolic ..."},
    ])
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Sequence

from ra_engine.verifier.schemas import EvidenceSpan

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Section detection
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Section:
    """A detected section within a clinical note."""

    name: str
    start: int  # char offset of first content char AFTER the header
    end: int    # char offset of last content char (exclusive)


# Canonical section header patterns.  Order matters: more specific headers
# must precede shorter ones so that e.g. "Assessment and Plan" wins over
# "Assessment".  Each tuple is (canonical_name, regex_pattern).
_SECTION_HEADER_PATTERNS: list[tuple[str, str]] = [
    ("Assessment/Plan",          r"assessment\s+and\s+plan"),
    ("Assessment/Plan",          r"assessment\s*/\s*plan"),
    ("Assessment/Plan",          r"a\s*/\s*p"),
    ("Assessment",               r"assessment"),
    ("Plan",                     r"plan(?:\s+of\s+care)?"),
    ("Impression/Plan",          r"impression\s+and\s+plan"),
    ("Impression/Plan",          r"impression\s*/\s*plan"),
    ("Impression",               r"impression"),
    ("Hospital Course",          r"hospital\s+course"),
    ("History of Present Illness", r"history\s+of\s+(?:the\s+)?present\s+illness"),
    ("HPI",                      r"hpi"),
    ("Chief Complaint",          r"chief\s+complaint"),
    ("Chief Complaint",          r"cc"),
    ("Problem List",             r"problem\s+list"),
    ("Active Problems",          r"active\s+problems"),
    ("Discharge Diagnoses",      r"discharge\s+diagnos[ei]s"),
    ("Diagnoses",                r"diagnos[ei]s"),
    ("Dx List",                  r"dx\s+list"),
    ("Past Medical History",     r"past\s+medical\s+history"),
    ("PMH",                      r"pmh"),
    ("Past Surgical History",    r"past\s+surgical\s+history"),
    ("PSH",                      r"psh"),
    ("Medical History",          r"medical\s+history"),
    ("Surgical History",         r"surgical\s+history"),
    ("Medications",              r"medications?(?:\s+(?:on\s+)?(?:admission|discharge))?"),
    ("Allergies",                r"allergies"),
    ("Social History",           r"social\s+history"),
    ("Family History",           r"family\s+(?:medical\s+)?history"),
    ("Review of Systems",        r"review\s+of\s+systems"),
    ("ROS",                      r"ros"),
    ("Physical Exam",            r"physical\s+exam(?:ination)?"),
    ("PE",                       r"pe"),
    ("Vitals",                   r"vital\s+signs?|vitals"),
    ("Labs",                     r"lab(?:oratory)?\s*(?:results?|data|values)?|labs"),
    ("Imaging",                  r"imaging|radiology|radiograph(?:ic)?(?:\s+findings?)?"),
    ("Procedures",               r"procedures?"),
    ("Operative Note",           r"operative\s+(?:note|report)"),
    ("Consultation",             r"consult(?:ation)?(?:\s+notes?)?"),
    ("ED Course",                r"(?:ed|emergency\s+department)\s+course"),
    ("Discharge Summary",        r"discharge\s+summary"),
    ("Discharge Instructions",   r"discharge\s+instructions"),
    ("Follow Up",                r"follow[\s-]?up"),
    ("Disposition",              r"disposition"),
]

# Pre-compile the unified section-header regex.  Each header must appear at
# the start of a line (possibly with leading whitespace) and be followed by
# a colon, dash, newline, or end-of-string.
_SECTION_HEADER_RE = re.compile(
    r"(?:^|\n)[ \t]*("
    + "|".join(f"(?:{pat})" for _, pat in _SECTION_HEADER_PATTERNS)
    + r")[ \t]*[:\-\n]",
    re.IGNORECASE,
)

# Build a lookup from lowered regex match -> canonical section name.
# We compile each pattern individually so we can identify which one matched.
_COMPILED_SECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    (name, re.compile(pat, re.IGNORECASE))
    for name, pat in _SECTION_HEADER_PATTERNS
]


def _canonical_section_name(header_text: str) -> str:
    """Map raw matched header text to its canonical section name."""
    stripped = header_text.strip()
    for canon_name, pat in _COMPILED_SECTION_PATTERNS:
        if pat.fullmatch(stripped):
            return canon_name
    # Fallback: title-case the raw text
    return stripped.title()


# ---------------------------------------------------------------------------
# Section-based relevance boosts
# ---------------------------------------------------------------------------

_SECTION_SCORE_BOOSTS: dict[str, float] = {
    "Assessment/Plan":           1.50,
    "Assessment":                1.50,
    "Plan":                      1.45,
    "Impression/Plan":           1.45,
    "Impression":                1.40,
    "Problem List":              1.40,
    "Active Problems":           1.40,
    "Discharge Diagnoses":       1.45,
    "Diagnoses":                 1.40,
    "Dx List":                   1.40,
    "Hospital Course":           1.25,
    "History of Present Illness": 1.20,
    "HPI":                       1.20,
    "ED Course":                 1.20,
    "Chief Complaint":           1.15,
    "Past Medical History":      1.10,
    "PMH":                       1.10,
    "Medical History":           1.10,
    "Consultation":              1.10,
    "Discharge Summary":         1.10,
    "Medications":               0.95,
    "Review of Systems":         1.00,
    "ROS":                       1.00,
    "Physical Exam":             0.90,
    "PE":                        0.90,
    "Vitals":                    0.80,
    "Labs":                      0.85,
    "Social History":            0.80,
    "Family History":            0.70,
    "Allergies":                 0.75,
    "Imaging":                   0.95,
    "Operative Note":            1.05,
    "Procedures":                1.00,
}


# ---------------------------------------------------------------------------
# Medical abbreviation expansion dictionary
# ---------------------------------------------------------------------------

ABBREVIATION_MAP: dict[str, list[str]] = {
    # Diabetes
    "dm":        ["diabetes mellitus", "diabetes"],
    "dm1":       ["type 1 diabetes mellitus", "type 1 diabetes", "t1dm"],
    "dm2":       ["type 2 diabetes mellitus", "type 2 diabetes", "t2dm"],
    "t1dm":      ["type 1 diabetes mellitus", "type 1 diabetes"],
    "t2dm":      ["type 2 diabetes mellitus", "type 2 diabetes"],
    "t2d":       ["type 2 diabetes"],
    "iddm":      ["insulin dependent diabetes mellitus"],
    "niddm":     ["non-insulin dependent diabetes mellitus"],
    "dka":       ["diabetic ketoacidosis"],
    "hhs":       ["hyperosmolar hyperglycemic state", "hyperosmolar hyperglycemic syndrome"],
    "a1c":       ["hemoglobin a1c", "hba1c", "glycated hemoglobin"],
    "hba1c":     ["hemoglobin a1c", "a1c", "glycated hemoglobin"],

    # Cardiovascular
    "chf":       ["congestive heart failure", "heart failure"],
    "hf":        ["heart failure", "congestive heart failure"],
    "hfref":     ["heart failure with reduced ejection fraction"],
    "hfpef":     ["heart failure with preserved ejection fraction"],
    "ef":        ["ejection fraction"],
    "lvef":      ["left ventricular ejection fraction"],
    "cad":       ["coronary artery disease"],
    "mi":        ["myocardial infarction", "heart attack"],
    "stemi":     ["st elevation myocardial infarction"],
    "nstemi":    ["non-st elevation myocardial infarction"],
    "acs":       ["acute coronary syndrome"],
    "afib":      ["atrial fibrillation"],
    "af":        ["atrial fibrillation"],
    "a-fib":     ["atrial fibrillation"],
    "aflutter":  ["atrial flutter"],
    "svt":       ["supraventricular tachycardia"],
    "vt":        ["ventricular tachycardia"],
    "vfib":      ["ventricular fibrillation"],
    "htn":       ["hypertension", "high blood pressure"],
    "bp":        ["blood pressure"],
    "sbp":       ["systolic blood pressure"],
    "dbp":       ["diastolic blood pressure"],
    "pvd":       ["peripheral vascular disease"],
    "pad":       ["peripheral arterial disease"],
    "dvt":       ["deep vein thrombosis", "deep venous thrombosis"],
    "pe":        ["pulmonary embolism"],
    "vte":       ["venous thromboembolism"],
    "aaa":       ["abdominal aortic aneurysm"],
    "avr":       ["aortic valve replacement"],
    "mvr":       ["mitral valve replacement"],
    "cabg":      ["coronary artery bypass graft", "coronary artery bypass grafting"],
    "pci":       ["percutaneous coronary intervention"],
    "icd":       ["implantable cardioverter defibrillator"],

    # Pulmonary
    "copd":      ["chronic obstructive pulmonary disease"],
    "sob":       ["shortness of breath", "dyspnea"],
    "doe":       ["dyspnea on exertion"],
    "ards":      ["acute respiratory distress syndrome"],
    "osa":       ["obstructive sleep apnea"],
    "csa":       ["central sleep apnea"],
    "pft":       ["pulmonary function test"],
    "pfts":      ["pulmonary function tests"],
    "fev1":      ["forced expiratory volume in 1 second"],
    "fvc":       ["forced vital capacity"],
    "ipf":       ["idiopathic pulmonary fibrosis"],
    "ild":       ["interstitial lung disease"],

    # Renal
    "ckd":       ["chronic kidney disease"],
    "aki":       ["acute kidney injury"],
    "arf":       ["acute renal failure"],
    "esrd":      ["end stage renal disease"],
    "eskd":      ["end stage kidney disease"],
    "gfr":       ["glomerular filtration rate"],
    "egfr":      ["estimated glomerular filtration rate"],
    "bun":       ["blood urea nitrogen"],
    "cr":        ["creatinine"],
    "rrt":       ["renal replacement therapy"],
    "hd":        ["hemodialysis"],

    # Hepatic / GI
    "hep":       ["hepatitis"],
    "hcv":       ["hepatitis c", "hepatitis c virus"],
    "hbv":       ["hepatitis b", "hepatitis b virus"],
    "nafld":     ["non-alcoholic fatty liver disease"],
    "nash":      ["non-alcoholic steatohepatitis"],
    "esld":      ["end stage liver disease"],
    "meld":      ["model for end-stage liver disease"],
    "gerd":      ["gastroesophageal reflux disease"],
    "gi":        ["gastrointestinal"],
    "gib":       ["gastrointestinal bleed", "gastrointestinal bleeding"],
    "ugib":      ["upper gastrointestinal bleed"],
    "lgib":      ["lower gastrointestinal bleed"],
    "ibd":       ["inflammatory bowel disease"],
    "uc":        ["ulcerative colitis"],
    "sbo":       ["small bowel obstruction"],

    # Neurological
    "cva":       ["cerebrovascular accident", "stroke"],
    "tia":       ["transient ischemic attack"],
    "ms":        ["multiple sclerosis"],
    "als":       ["amyotrophic lateral sclerosis"],
    "sz":        ["seizure"],
    "loc":       ["loss of consciousness"],
    "ams":       ["altered mental status"],
    "gcs":       ["glasgow coma scale"],

    # Infectious
    "uti":       ["urinary tract infection"],
    "uri":       ["upper respiratory infection"],
    "lrti":      ["lower respiratory tract infection"],
    "cap":       ["community acquired pneumonia"],
    "hap":       ["hospital acquired pneumonia"],
    "vap":       ["ventilator associated pneumonia"],
    "mrsa":      ["methicillin resistant staphylococcus aureus"],
    "vre":       ["vancomycin resistant enterococcus"],
    "hiv":       ["human immunodeficiency virus"],
    "aids":      ["acquired immunodeficiency syndrome"],
    "tb":        ["tuberculosis"],
    "ssti":      ["skin and soft tissue infection"],

    # Endocrine / metabolic
    "tsh":       ["thyroid stimulating hormone"],
    "t3":        ["triiodothyronine"],
    "t4":        ["thyroxine"],
    "pth":       ["parathyroid hormone"],
    "bmi":       ["body mass index"],

    # Musculoskeletal
    "ra":        ["rheumatoid arthritis"],
    "oa":        ["osteoarthritis"],
    "sle":       ["systemic lupus erythematosus", "lupus"],
    "jra":       ["juvenile rheumatoid arthritis"],
    "djd":       ["degenerative joint disease"],

    # Oncology
    "ca":        ["cancer", "carcinoma"],
    "mets":      ["metastases", "metastatic disease"],
    "nsclc":     ["non-small cell lung cancer"],
    "sclc":      ["small cell lung cancer"],
    "crc":       ["colorectal cancer"],
    "hcc":       ["hepatocellular carcinoma"],
    "rcc":       ["renal cell carcinoma"],
    "aml":       ["acute myeloid leukemia"],
    "all":       ["acute lymphoblastic leukemia"],
    "cml":       ["chronic myeloid leukemia"],
    "cll":       ["chronic lymphocytic leukemia"],
    "nhl":       ["non-hodgkin lymphoma"],
    "hl":        ["hodgkin lymphoma"],
    "mm":        ["multiple myeloma"],

    # Hematology
    "anemia":    ["anemia"],
    "ida":       ["iron deficiency anemia"],
    "dic":       ["disseminated intravascular coagulation"],
    "itp":       ["immune thrombocytopenic purpura"],
    "ttp":       ["thrombotic thrombocytopenic purpura"],
    "hus":       ["hemolytic uremic syndrome"],
    "plt":       ["platelet", "platelets"],
    "inr":       ["international normalized ratio"],
    "ptt":       ["partial thromboplastin time"],

    # Psychiatry
    "mdd":       ["major depressive disorder"],
    "gad":       ["generalized anxiety disorder"],
    "ptsd":      ["post traumatic stress disorder"],
    "ocd":       ["obsessive compulsive disorder"],
    "adhd":      ["attention deficit hyperactivity disorder"],
    "si":        ["suicidal ideation"],
    "hi":        ["homicidal ideation"],
    "etoh":      ["alcohol", "ethanol"],

    # General / procedural
    "or":        ["operating room"],
    "icu":       ["intensive care unit"],
    "ccu":       ["coronary care unit"],
    "er":        ["emergency room", "emergency department"],
    "ed":        ["emergency department"],
    "snf":       ["skilled nursing facility"],
    "ltac":      ["long term acute care"],
    "npo":       ["nothing by mouth"],
    "prn":       ["as needed"],
    "bid":       ["twice daily"],
    "tid":       ["three times daily"],
    "qid":       ["four times daily"],
    "qd":        ["once daily"],
    "po":        ["by mouth"],
    "iv":        ["intravenous"],
    "im":        ["intramuscular"],
    "sc":        ["subcutaneous"],
    "sq":        ["subcutaneous"],
    "fx":        ["fracture"],
    "sx":        ["symptoms"],
    "tx":        ["treatment"],
    "dx":        ["diagnosis"],
    "hx":        ["history"],
    "rx":        ["prescription", "medication"],
    "pmh":       ["past medical history"],
    "fhx":       ["family history"],
    "shx":       ["social history"],
    "ros":       ["review of systems"],
    "wbc":       ["white blood cell", "white blood cells"],
    "rbc":       ["red blood cell", "red blood cells"],
    "hgb":       ["hemoglobin"],
    "hct":       ["hematocrit"],
    "bmp":       ["basic metabolic panel"],
    "cmp":       ["comprehensive metabolic panel"],
    "cbc":       ["complete blood count"],
    "abg":       ["arterial blood gas"],
    "bnp":       ["brain natriuretic peptide", "b-type natriuretic peptide"],
    "pro-bnp":   ["pro-brain natriuretic peptide"],
    "nt-probnp": ["n-terminal pro b-type natriuretic peptide"],
    "ct":        ["computed tomography"],
    "mri":       ["magnetic resonance imaging"],
    "cxr":       ["chest x-ray", "chest x ray", "chest radiograph"],
    "ekg":       ["electrocardiogram", "ecg"],
    "ecg":       ["electrocardiogram", "ekg"],
    "echo":      ["echocardiogram"],
    "tte":       ["transthoracic echocardiogram"],
    "tee":       ["transesophageal echocardiogram"],
    "lp":        ["lumbar puncture"],
    "eeg":       ["electroencephalogram"],
    "emg":       ["electromyography"],
}


# ---------------------------------------------------------------------------
# Condition-family regex patterns keyed by ICD-10 prefix
# ---------------------------------------------------------------------------

# Each entry maps ICD-10 code prefixes to a list of regex patterns that
# capture clinically relevant phrases in the note text.  Patterns should
# use raw strings and re.IGNORECASE will be applied at compile time.

CONDITION_PATTERNS: dict[str, list[str]] = {
    # ── Diabetes (E08-E13) ──────────────────────────────────────
    "E08": [
        r"diabetes\s+(?:mellitus\s+)?due\s+to\s+underlying\s+condition",
        r"secondary\s+diabetes",
    ],
    "E09": [
        r"drug[\s-]+(?:or\s+chemical[\s-]+)?induced\s+diabetes",
    ],
    "E10": [
        r"type\s*1\s+diabet\w*",
        r"t1d[m]?\b",
        r"iddm\b",
        r"insulin[\s-]+dependent\s+diabet\w*",
        r"juvenile[\s-]+onset\s+diabet\w*",
    ],
    "E11": [
        r"type\s*2\s+diabet\w*",
        r"t2d[m]?\b",
        r"niddm\b",
        r"non[\s-]+insulin[\s-]+dependent\s+diabet\w*",
        r"adult[\s-]+onset\s+diabet\w*",
        r"(?:dm|diabetes)\s+(?:type\s+)?(?:ii|2)\b",
        r"diabet(?:es|ic)\b",
        r"(?:hba1c|a1c|hemoglobin\s+a1c)\s*(?:of\s+)?(?:=\s*)?\d+(?:\.\d+)?%?",
        r"(?:metformin|glipizide|glyburide|glimepiride|sitagliptin|insulin\s+(?:glargine|lispro|aspart|detemir|novolog|lantus|humalog))\s+\d+",
        r"(?:metformin|glipizide|glyburide|glimepiride|sitagliptin|pioglitazone|canagliflozin|empagliflozin|dapagliflozin|semaglutide|liraglutide|dulaglutide|ozempic|trulicity|jardiance|farxiga|invokana|januvia)\b",
        r"hyperglycemia",
        r"(?:fasting\s+)?(?:blood\s+)?(?:glucose|sugar)\s*(?:of\s+)?(?:=\s*)?\d{3,}",
        r"diabetic\s+(?:nephropathy|retinopathy|neuropathy|foot\s+ulcer|ketoacidosis|amyotrophy)",
    ],
    "E13": [
        r"other\s+specified\s+diabetes",
    ],

    # ── Heart failure (I50) ─────────────────────────────────────
    "I50": [
        r"(?:congestive\s+)?heart\s+failure",
        r"chf\b",
        r"hf(?:ref|pef)?\b",
        r"systolic\s+(?:heart\s+failure|dysfunction)",
        r"diastolic\s+(?:heart\s+failure|dysfunction)",
        r"(?:left|right)\s+(?:sided\s+)?heart\s+failure",
        r"(?:acute\s+(?:on\s+chronic\s+)?)?(?:decompensated\s+)?heart\s+failure",
        r"cardiomyopathy",
        r"ejection\s+fraction\s*(?:of\s+)?(?:=\s*)?(?:approximately\s+)?\d+%?",
        r"(?:ef|lvef)\s*(?:of\s+)?(?:=\s*)?(?:approximately\s+)?\d+%?",
        r"(?:bnp|nt-?probnp|pro-?bnp|b-?type\s+natriuretic)\s*(?:of\s+)?(?:=\s*)?\d+",
        r"(?:volume\s+overload|fluid\s+overload|pulmonary\s+(?:edema|congestion))",
        r"(?:diuretic|furosemide|lasix|bumetanide|bumex|torsemide|spironolactone|eplerenone|entresto|sacubitril|carvedilol|metoprolol)\b",
        r"(?:lower\s+extremity|peripheral|pedal|bilateral)\s+(?:edema|swelling)",
        r"jugular\s+venous\s+(?:distension|distention|pressure)",
        r"nyha\s+class\s+(?:i{1,4}|[1-4])",
    ],

    # ── CKD (N18) ──────────────────────────────────────────────
    "N18": [
        r"chronic\s+kidney\s+disease",
        r"ckd\s*(?:stage\s*)?(?:[1-5]|i{1,5}|v|iv|iii|ii|i)?\b",
        r"chronic\s+renal\s+(?:failure|insufficiency|disease)",
        r"end[\s-]+stage\s+(?:renal|kidney)\s+disease",
        r"es[rk]d\b",
        r"(?:e?gfr|glomerular\s+filtration\s+rate)\s*(?:of\s+)?(?:=\s*)?<?=?\d+",
        r"creatinine\s*(?:of\s+)?(?:=\s*)?\d+(?:\.\d+)?",
        r"(?:on\s+)?(?:hemodialysis|peritoneal\s+dialysis|dialysis)",
        r"(?:renal|kidney)\s+transplant",
        r"nephrotic\s+syndrome",
        r"proteinuria",
        r"albuminuria",
    ],

    # ── COPD / respiratory (J40-J47) ───────────────────────────
    "J4": [
        r"chronic\s+obstructive\s+pulmonary\s+disease",
        r"copd\b",
        r"emphysema",
        r"chronic\s+bronchitis",
        r"(?:copd|emphysema|chronic\s+bronchitis)\s+(?:exacerbation|flare)",
        r"(?:acute\s+)?exacerbation\s+of\s+(?:copd|chronic\s+(?:obstructive|bronchitis))",
        r"(?:fev1|fvc|fev1/fvc)\s*(?:of\s+)?(?:=\s*)?\d+",
        r"(?:albuterol|ipratropium|tiotropium|spiriva|symbicort|advair|breo|trelegy|anoro)\b",
        r"(?:home\s+)?(?:oxygen|o2)\s+(?:therapy|requirement|use|dependent)",
        r"(?:pulmonary\s+function\s+test|pft|spirometry)",
        r"gold\s+(?:stage|class|group)\s+(?:[1-4]|[a-d]|i{1,4})\b",
    ],

    # ── Asthma (J45) ──────────────────────────────────────────
    "J45": [
        r"asthma\b",
        r"(?:mild|moderate|severe)\s+(?:persistent\s+)?asthma",
        r"(?:acute\s+)?asthma\s+(?:exacerbation|attack|flare)",
        r"(?:status\s+)?asthmaticus",
        r"(?:reactive\s+airway|bronchospasm|wheezing)\b",
        r"(?:albuterol|levalbuterol|montelukast|singulair|flovent|fluticasone|qvar|pulmicort)\b",
    ],

    # ── Cancer / neoplasms (C00-C96, D00-D49) ─────────────────
    "C": [
        r"(?:malignant\s+)?(?:neoplasm|tumor|tumour|carcinoma|sarcoma|lymphoma|leukemia|melanoma)\b",
        r"(?:stage\s+)?(?:i{1,4}|[1-4]|iv[abc]?|iii[abc]?)\s+(?:cancer|carcinoma|neoplasm)",
        r"(?:metastat\w+|metastases|mets)\b",
        r"(?:chemotherapy|chemo|radiation\s+(?:therapy|treatment)|immunotherapy|targeted\s+therapy)\b",
        r"(?:oncology|oncologist)\s+(?:consult|follow[\s-]?up|visit)",
        r"(?:tumor\s+)?(?:tnm|staging)\s+(?:t[0-4]|n[0-3]|m[01])",
        r"(?:biopsy|pathology)\s+(?:shows?|revealed?|confirmed?|consistent\s+with)",
        r"(?:adenocarcinoma|squamous\s+cell|basal\s+cell|transitional\s+cell)\b",
        r"cancer\b",
    ],

    # ── Cerebrovascular (I60-I69, G45) ─────────────────────────
    "I6": [
        r"(?:cerebrovascular\s+)?(?:accident|event)",
        r"cva\b",
        r"stroke\b",
        r"(?:cerebral|intracranial)\s+(?:hemorrhage|infarct(?:ion)?|ischemia)",
        r"(?:transient\s+ischemic\s+attack|tia)\b",
        r"(?:carotid\s+)?(?:stenosis|occlusion|dissection)\b",
    ],
    "G45": [
        r"transient\s+ischemic\s+attack",
        r"tia\b",
    ],

    # ── Peripheral vascular disease (I70-I79) ──────────────────
    "I7": [
        r"peripheral\s+(?:vascular|arterial)\s+disease",
        r"(?:pvd|pad)\b",
        r"(?:claudication|intermittent\s+claudication)\b",
        r"(?:critical\s+)?limb\s+ischemia",
        r"(?:aortic|iliac|femoral|popliteal)\s+(?:stenosis|occlusion|aneurysm)",
        r"(?:arterial|vascular)\s+(?:insufficiency|occlusive\s+disease)",
        r"(?:amputation|gangrene)\b",
    ],

    # ── Obesity (E66) ─────────────────────────────────────────
    "E66": [
        r"(?:morbid\s+)?obesity",
        r"obese\b",
        r"bmi\s*(?:of\s+)?(?:=\s*)?\d+(?:\.\d+)?",
        r"body\s+mass\s+index\s*(?:of\s+)?(?:=\s*)?\d+(?:\.\d+)?",
        r"(?:bariatric|gastric\s+(?:bypass|sleeve|band))\b",
        r"class\s+(?:i{1,3}|[1-3])\s+obesity",
    ],

    # ── Liver disease (K70-K77) ───────────────────────────────
    "K7": [
        r"cirrhosis",
        r"(?:hepatic|liver)\s+(?:failure|fibrosis|disease|dysfunction|insufficiency)",
        r"(?:alcoholic|non-?alcoholic)\s+(?:liver\s+disease|steatohepatitis|fatty\s+liver)",
        r"(?:nafld|nash|esld)\b",
        r"(?:meld\s+(?:score\s+)?(?:of\s+)?(?:=\s*)?\d+)\b",
        r"(?:hepatic\s+)?encephalopathy",
        r"(?:ascites|varices|variceal\s+bleed)\b",
        r"(?:portal\s+hypertension)\b",
        r"(?:liver\s+transplant)\b",
    ],

    # ── Hepatitis (B15-B19) ───────────────────────────────────
    "B1": [
        r"hepatitis\s+[a-e]\b",
        r"(?:hcv|hbv|hav|hev|hdv)\b",
        r"(?:chronic|acute)\s+hepatitis",
        r"hepatitis\s+[bc]\s+(?:virus|infection|antibody|antigen)",
        r"(?:viral\s+)?hepatitis\b",
    ],

    # ── HIV / AIDS (B20-B24, Z21) ─────────────────────────────
    "B20": [
        r"(?:hiv|human\s+immunodeficiency\s+virus)\b",
        r"aids\b",
        r"acquired\s+immunodeficiency\s+syndrome",
        r"(?:hiv\s+)?(?:viral\s+load|cd4\s+count)",
        r"(?:antiretroviral|art|haart)\b",
    ],
    "Z21": [
        r"(?:hiv|human\s+immunodeficiency\s+virus)\s+(?:positive|status)",
        r"asymptomatic\s+(?:hiv|human\s+immunodeficiency)",
    ],

    # ── Sepsis (A40-A41, R65) ─────────────────────────────────
    "A4": [
        r"(?:sepsis|septicemia|septic\s+shock)\b",
        r"(?:severe\s+sepsis)\b",
        r"(?:bacteremia|fungemia)\b",
        r"(?:blood\s+culture|cultures?)\s+(?:positive|grew|growing)",
        r"(?:sofa|qsofa)\s+(?:score\s+)?(?:of\s+)?(?:=\s*)?\d+",
        r"(?:vasopressor|norepinephrine|levophed|vasopressin|phenylephrine|dopamine)\b",
        r"(?:lactate|lactic\s+acid)\s*(?:of\s+)?(?:=\s*)?[>]?\s*\d+(?:\.\d+)?",
    ],
    "R65": [
        r"(?:sirs|systemic\s+inflammatory\s+response)\b",
        r"(?:sepsis|severe\s+sepsis|septic\s+shock)\b",
    ],

    # ── Dementia (F01-F03, G30-G31) ───────────────────────────
    "F0": [
        r"(?:vascular\s+)?dementia",
        r"alzheimer(?:'?s)?\s*(?:disease|dementia)?",
        r"(?:cognitive\s+(?:decline|impairment|deficit))\b",
        r"(?:frontotemporal|lewy\s+body)\s+(?:dementia|disease)",
        r"(?:mmse|moca)\s*(?:score\s+)?(?:of\s+)?(?:=\s*)?\d+",
        r"(?:confusion|disorientation|memory\s+(?:loss|impairment))\b",
    ],
    "G30": [
        r"alzheimer(?:'?s)?\s*(?:disease|dementia)?",
        r"(?:early|late)[\s-]+onset\s+alzheimer",
    ],

    # ── Schizophrenia / psychotic (F20-F29) ───────────────────
    "F2": [
        r"schizophrenia",
        r"(?:schizoaffective|schizophreniform)\s+disorder",
        r"(?:psychotic|psychosis)\b",
        r"(?:auditory|visual)\s+hallucinations?",
        r"(?:paranoid|catatonic|disorganized)\s+(?:schizophrenia|type)",
        r"(?:clozapine|olanzapine|risperidone|quetiapine|aripiprazole|haloperidol|ziprasidone)\b",
    ],

    # ── Bipolar / mood (F30-F31) ──────────────────────────────
    "F3": [
        r"(?:bipolar|manic[\s-]+depressive)\s+(?:disorder|illness)",
        r"(?:mania|manic\s+episode|hypomania)\b",
        r"(?:major\s+depressive\s+disorder|mdd)\b",
        r"(?:depression|depressed)\b",
        r"(?:lithium|valproic\s+acid|lamotrigine|carbamazepine)\b",
    ],

    # ── Rheumatic / autoimmune (M05-M06, M32-M36) ─────────────
    "M0": [
        r"rheumatoid\s+arthritis",
        r"(?:ra|rheumatoid)\b",
        r"(?:seropositive|seronegative)\s+rheumatoid",
        r"(?:methotrexate|hydroxychloroquine|plaquenil|sulfasalazine|leflunomide|adalimumab|humira|etanercept|enbrel|infliximab|remicade|rituximab|tofacitinib)\b",
    ],
    "M32": [
        r"(?:systemic\s+lupus\s+erythematosus|sle|lupus)\b",
        r"(?:lupus\s+nephritis)\b",
        r"(?:anti-?dsdna|ana)\s+(?:positive|elevated|antibod)",
    ],

    # ── Spinal cord / paralysis (G82) ────────────────────────
    "G82": [
        r"(?:paraplegia|paraplegic|quadriplegia|quadriplegic|tetraplegia|tetraplegic)\b",
        r"(?:spinal\s+cord\s+(?:injury|compression|lesion))\b",
    ],

    # ── Substance use (F10-F19) ───────────────────────────────
    "F1": [
        r"(?:alcohol|opioid|cocaine|methamphetamine|amphetamine|cannabis|marijuana|benzodiazepine|sedative|inhalant)\s+(?:use\s+disorder|dependence|abuse|intoxication|withdrawal)\b",
        r"(?:substance|drug)\s+(?:use\s+disorder|abuse|dependence)\b",
        r"(?:etoh|ethanol)\s+(?:abuse|dependence|withdrawal)\b",
        r"(?:suboxone|buprenorphine|naltrexone|methadone\s+(?:maintenance|clinic|program))\b",
    ],

    # ── Transplant status (Z94) ──────────────────────────────
    "Z94": [
        r"(?:kidney|renal|liver|hepatic|heart|cardiac|lung|pulmonary|bone\s+marrow|stem\s+cell|pancreas|intestin\w+|corneal)\s+transplant\b",
        r"(?:transplant\s+recipient)\b",
        r"(?:immunosuppres\w+|tacrolimus|cyclosporine|mycophenolate|sirolimus|everolimus|prednisone|azathioprine)\b",
    ],

    # ── Protein-calorie malnutrition (E40-E46) ────────────────
    "E4": [
        r"(?:protein[\s-]+calorie\s+)?malnutrition",
        r"(?:severe|moderate|mild)\s+malnutrition",
        r"(?:kwashiorkor|marasmus)\b",
        r"(?:cachexia|wasting)\b",
        r"(?:albumin|prealbumin)\s*(?:of\s+)?(?:=\s*)?<?=?\d+(?:\.\d+)?",
        r"(?:unintentional|involuntary)\s+weight\s+loss",
    ],

    # ── Pressure ulcers (L89) ────────────────────────────────
    "L89": [
        r"(?:pressure\s+(?:ulcer|injury|sore)|decubitus\s+ulcer|bed\s+sore)\b",
        r"(?:stage\s+)?(?:[1-4]|i{1,4}|unstageable)\s+(?:pressure\s+(?:ulcer|injury))",
        r"(?:sacral|coccygeal|heel|ischial|trochanteric)\s+(?:pressure\s+)?(?:ulcer|wound|injury)\b",
    ],

    # ── Amputation (Z89) ─────────────────────────────────────
    "Z89": [
        r"(?:above|below)[\s-]+(?:knee|elbow)\s+amputation",
        r"(?:bka|aka|bea|aea)\b",
        r"(?:toe|finger|hand|foot|forefoot|transmetatarsal)\s+amputation",
        r"amputation\s+(?:status|stump)",
        r"amputee\b",
    ],

    # ── Cystic fibrosis (E84) ────────────────────────────────
    "E84": [
        r"cystic\s+fibrosis",
        r"cf\s+(?:exacerbation|related|patient)",
        r"(?:cftr\s+)?(?:mutation|genotype)",
    ],

    # ── Coagulation defects (D65-D68) ────────────────────────
    "D6": [
        r"(?:hemophilia|haemophilia)\s*[abc]?\b",
        r"(?:von\s+willebrand|vwd)\b",
        r"(?:dic|disseminated\s+intravascular\s+coagulation)\b",
        r"(?:coagulopathy|coagulation\s+(?:disorder|defect|deficiency))\b",
        r"(?:factor\s+(?:v|viii|ix|xi|vii)\s+deficiency)\b",
        r"(?:anticoagulant|warfarin|coumadin|heparin|enoxaparin|lovenox|rivaroxaban|xarelto|apixaban|eliquis)\b",
    ],

    # ── Thyroid (E00-E07) ────────────────────────────────────
    "E0": [
        r"(?:hypothyroid\w*|hyperthyroid\w*)\b",
        r"(?:hashimoto|graves)\s*(?:'?s)?\s*(?:disease|thyroiditis)?",
        r"(?:thyroid\s+(?:nodule|cancer|storm|dysfunction))\b",
        r"(?:tsh|thyroid\s+stimulating\s+hormone)\s*(?:of\s+)?(?:=\s*)?\d+(?:\.\d+)?",
        r"(?:levothyroxine|synthroid|methimazole|ptu|propylthiouracil)\b",
    ],

    # ── Atrial fibrillation (I48) ────────────────────────────
    "I48": [
        r"(?:atrial\s+fibrillation|a[\s-]*fib|afib)\b",
        r"(?:atrial\s+flutter|aflutter)\b",
        r"(?:paroxysmal|persistent|permanent|chronic)\s+(?:atrial\s+fibrillation|a[\s-]*fib)",
        r"(?:rate\s+control|rhythm\s+control|cardioversion|ablation)\b",
        r"(?:amiodarone|flecainide|sotalol|dofetilide|dronedarone|diltiazem|digoxin)\b",
    ],

    # ── Hypertension (I10-I16) ───────────────────────────────
    "I1": [
        r"(?:essential\s+)?hypertension",
        r"(?:hypertensive\s+(?:heart|renal|crisis|emergency|urgency))\b",
        r"htn\b",
        r"(?:elevated|high)\s+blood\s+pressure",
        r"(?:bp|blood\s+pressure)\s*(?:of\s+)?(?:=\s*)?\d+\s*/\s*\d+",
        r"(?:amlodipine|lisinopril|losartan|valsartan|hydrochlorothiazide|hctz|chlorthalidone|atenolol|metoprolol|nifedipine|olmesartan|irbesartan|benazepril|enalapril|ramipril)\b",
    ],

    # ── Venous thromboembolism (I26, I82) ────────────────────
    "I26": [
        r"pulmonary\s+embol(?:ism|us)\b",
        r"(?:pe|pte)\b",
        r"(?:ct\s+(?:pulmonary\s+)?angiogra\w+|ctpa)\b",
    ],
    "I82": [
        r"(?:deep\s+vein\s+thrombosis|deep\s+venous\s+thrombosis|dvt)\b",
        r"(?:venous\s+thromboembolism|vte)\b",
        r"(?:upper|lower)\s+extremity\s+(?:dvt|thrombus|thrombosis)\b",
    ],
}

# Pre-compile all condition patterns
_COMPILED_CONDITION_PATTERNS: dict[str, list[re.Pattern]] = {}
for _prefix, _patterns in CONDITION_PATTERNS.items():
    _COMPILED_CONDITION_PATTERNS[_prefix] = [
        re.compile(p, re.IGNORECASE) for p in _patterns
    ]


# ---------------------------------------------------------------------------
# Helper: expand tokens through abbreviation map
# ---------------------------------------------------------------------------

def _expand_text(text: str) -> str:
    """Expand known medical abbreviations in *text* for matching purposes.

    Returns a lowered string with abbreviations expanded inline, preserving
    the original text and appending expansions.
    """
    lowered = text.lower()
    tokens = re.findall(r"[a-z0-9/\-]+", lowered)
    expansions: list[str] = []
    for tok in tokens:
        clean = tok.strip("-/")
        if clean in ABBREVIATION_MAP:
            expansions.extend(ABBREVIATION_MAP[clean])
    if expansions:
        return lowered + " " + " ".join(expansions)
    return lowered


def _tokenize(text: str) -> set[str]:
    """Split text into a set of lowered alpha-numeric tokens."""
    return set(re.findall(r"[a-z0-9]+", text.lower()))


# ---------------------------------------------------------------------------
# SpanProposer
# ---------------------------------------------------------------------------

class SpanProposer:
    """Deterministic evidence span proposer for ICD/HCC verification.

    Proposes candidate evidence spans (with character offsets and section
    attribution) for each ICD candidate by combining:
      1. Section-aware ICD description fuzzy matching
      2. Condition-family regex templates
      3. Medical abbreviation / synonym expansion

    The LLM verifier is constrained to pick among proposed spans or return
    ``supported=false``.

    Parameters
    ----------
    min_token_overlap : float
        Minimum fraction of ICD description tokens that must appear in a
        candidate span for it to be considered a description match.
        Default ``0.35``.
    context_window : int
        Number of characters on each side of a regex match to include as
        surrounding context in the proposed span.  Default ``80``.
    max_spans_per_candidate : int
        Maximum number of spans returned per ICD candidate.  Default ``15``.
    min_score : float
        Minimum relevance score for a span to be included.  Default ``0.10``.
    """

    def __init__(
        self,
        min_token_overlap: float = 0.35,
        context_window: int = 80,
        max_spans_per_candidate: int = 15,
        min_score: float = 0.10,
    ) -> None:
        self._min_token_overlap = min_token_overlap
        self._context_window = context_window
        self._max_spans = max_spans_per_candidate
        self._min_score = min_score
        logger.debug(
            "SpanProposer initialised  min_overlap=%.2f  ctx_window=%d  "
            "max_spans=%d  min_score=%.2f",
            min_token_overlap, context_window, max_spans_per_candidate,
            min_score,
        )

    # ------------------------------------------------------------------
    # Public: propose spans for a single ICD candidate
    # ------------------------------------------------------------------

    def propose(
        self,
        note_text: str,
        icd_code: str,
        icd_description: str,
    ) -> list[EvidenceSpan]:
        """Propose evidence spans for a single ICD candidate.

        Parameters
        ----------
        note_text : str
            The full clinical note text.
        icd_code : str
            ICD-10-CM code (e.g. ``"E11.65"``).
        icd_description : str
            Human-readable ICD description.

        Returns
        -------
        list[EvidenceSpan]
            Proposed spans sorted by relevance score descending, capped at
            ``max_spans_per_candidate``.  Each span has ``start``, ``end``,
            ``text``, and ``section`` populated.
        """
        if not note_text or not icd_code:
            return []

        sections = self._detect_sections(note_text)

        # Collect raw candidate spans with scores
        raw_spans: list[tuple[int, int, str, str, float]] = []
        # Each entry is (start, end, text, section_name, score)

        # Strategy 1: ICD description fuzzy matching
        raw_spans.extend(
            self._match_description(note_text, icd_description, sections)
        )

        # Strategy 2: Condition-family regex patterns
        raw_spans.extend(
            self._match_condition_patterns(note_text, icd_code, sections)
        )

        # Strategy 3: Abbreviation / synonym matching
        raw_spans.extend(
            self._match_synonyms(note_text, icd_description, sections)
        )

        if not raw_spans:
            logger.debug("No spans proposed for %s (%s)", icd_code, icd_description[:50])
            return []

        # Deduplicate overlapping spans (keep higher-scored)
        merged = self._merge_overlapping(raw_spans)

        # Filter by minimum score and cap count
        filtered = [
            (s, e, txt, sec, sc)
            for s, e, txt, sec, sc in merged
            if sc >= self._min_score
        ]
        filtered.sort(key=lambda x: -x[4])
        filtered = filtered[: self._max_spans]

        # Convert to EvidenceSpan
        result: list[EvidenceSpan] = []
        for start, end, text, section, score in filtered:
            result.append(EvidenceSpan(
                start=start,
                end=end,
                text=text,
                section=section,
            ))

        logger.debug(
            "Proposed %d span(s) for %s (%s)  top_score=%.3f",
            len(result), icd_code, icd_description[:40],
            filtered[0][4] if filtered else 0.0,
        )
        return result

    # ------------------------------------------------------------------
    # Public: propose spans for a batch of ICD candidates
    # ------------------------------------------------------------------

    def propose_batch(
        self,
        note_text: str,
        candidates: list[dict],
    ) -> dict[str, list[EvidenceSpan]]:
        """Propose evidence spans for multiple ICD candidates at once.

        Parameters
        ----------
        note_text : str
            The full clinical note text.
        candidates : list[dict]
            Each dict must have ``"icd_code"`` and ``"icd_description"`` keys.

        Returns
        -------
        dict[str, list[EvidenceSpan]]
            Mapping from ICD code to its list of proposed evidence spans.
        """
        if not note_text or not candidates:
            return {}

        # Pre-compute sections once for all candidates
        sections = self._detect_sections(note_text)

        results: dict[str, list[EvidenceSpan]] = {}

        for cand in candidates:
            icd_code = cand.get("icd_code", "")
            icd_description = cand.get("icd_description", "")
            if not icd_code:
                continue

            raw_spans: list[tuple[int, int, str, str, float]] = []

            raw_spans.extend(
                self._match_description(note_text, icd_description, sections)
            )
            raw_spans.extend(
                self._match_condition_patterns(note_text, icd_code, sections)
            )
            raw_spans.extend(
                self._match_synonyms(note_text, icd_description, sections)
            )

            if not raw_spans:
                results[icd_code] = []
                continue

            merged = self._merge_overlapping(raw_spans)
            filtered = [
                (s, e, txt, sec, sc)
                for s, e, txt, sec, sc in merged
                if sc >= self._min_score
            ]
            filtered.sort(key=lambda x: -x[4])
            filtered = filtered[: self._max_spans]

            spans: list[EvidenceSpan] = []
            for start, end, text, section, score in filtered:
                spans.append(EvidenceSpan(
                    start=start,
                    end=end,
                    text=text,
                    section=section,
                ))
            results[icd_code] = spans

        logger.info(
            "SpanProposer batch: %d candidates, %d with spans",
            len(candidates),
            sum(1 for v in results.values() if v),
        )
        return results

    # ------------------------------------------------------------------
    # Section detection
    # ------------------------------------------------------------------

    def _detect_sections(
        self,
        note_text: str,
    ) -> list[tuple[str, int, int]]:
        """Parse a clinical note into typed sections.

        Returns a list of ``(section_name, start, end)`` tuples covering
        the entire note text.  If no section headers are detected, the
        entire note is returned as a single ``"Unstructured"`` section.

        Parameters
        ----------
        note_text : str
            Full clinical note text.

        Returns
        -------
        list[tuple[str, int, int]]
            ``(canonical_section_name, content_start, content_end)``
            sorted by ``content_start``.
        """
        # Find all section header matches
        header_positions: list[tuple[str, int, int]] = []

        for m in _SECTION_HEADER_RE.finditer(note_text):
            header_text = m.group(1).strip()
            canon = _canonical_section_name(header_text)
            # Content starts after the header delimiter (colon/dash/newline)
            content_start = m.end()
            header_positions.append((canon, m.start(), content_start))

        if not header_positions:
            return [("Unstructured", 0, len(note_text))]

        # Sort by position
        header_positions.sort(key=lambda x: x[1])

        # Build sections -- each section's content runs from its content_start
        # to the start of the next header (or end of text).
        sections: list[tuple[str, int, int]] = []

        # Text before the first header
        if header_positions[0][1] > 0:
            sections.append(("Preamble", 0, header_positions[0][1]))

        for i, (name, _header_start, content_start) in enumerate(header_positions):
            if i + 1 < len(header_positions):
                content_end = header_positions[i + 1][1]
            else:
                content_end = len(note_text)
            sections.append((name, content_start, content_end))

        return sections

    # ------------------------------------------------------------------
    # Strategy 1: ICD description token-overlap matching
    # ------------------------------------------------------------------

    def _match_description(
        self,
        note_text: str,
        icd_description: str,
        sections: list[tuple[str, int, int]],
    ) -> list[tuple[int, int, str, str, float]]:
        """Find spans whose tokens overlap substantially with the ICD description.

        Uses a sliding-window approach within each section, expanding
        abbreviations in both the description and the note text.

        Returns
        -------
        list[tuple[int, int, str, str, float]]
            ``(start, end, text, section_name, score)``
        """
        if not icd_description:
            return []

        expanded_desc = _expand_text(icd_description)
        desc_tokens = _tokenize(expanded_desc)
        if not desc_tokens:
            return []

        results: list[tuple[int, int, str, str, float]] = []

        for section_name, sec_start, sec_end in sections:
            section_text = note_text[sec_start:sec_end]
            if not section_text.strip():
                continue

            boost = _SECTION_SCORE_BOOSTS.get(section_name, 1.0)

            # Split section into sentences for matching granularity
            sentences = self._split_sentences(section_text)

            for sent_text, sent_offset in sentences:
                if len(sent_text.strip()) < 5:
                    continue

                expanded_sent = _expand_text(sent_text)
                sent_tokens = _tokenize(expanded_sent)
                if not sent_tokens:
                    continue

                # Compute overlap: fraction of description tokens found
                overlap = len(desc_tokens & sent_tokens) / len(desc_tokens)

                if overlap >= self._min_token_overlap:
                    abs_start = sec_start + sent_offset
                    abs_end = abs_start + len(sent_text)
                    score = min(overlap * boost, 1.0)

                    results.append((
                        abs_start,
                        abs_end,
                        note_text[abs_start:abs_end],
                        section_name,
                        score,
                    ))

        return results

    # ------------------------------------------------------------------
    # Strategy 2: Condition-family regex pattern matching
    # ------------------------------------------------------------------

    def _match_condition_patterns(
        self,
        note_text: str,
        icd_code: str,
        sections: list[tuple[str, int, int]],
    ) -> list[tuple[int, int, str, str, float]]:
        """Find spans matching condition-family regex patterns for the ICD code.

        Looks up patterns by progressively shorter prefixes of the ICD code
        (e.g. ``E11.65`` -> ``E11.6`` -> ``E11`` -> ``E1`` -> ``E``).

        Returns
        -------
        list[tuple[int, int, str, str, float]]
            ``(start, end, text, section_name, score)``
        """
        # Normalize code for prefix lookup (remove dots)
        code_clean = icd_code.replace(".", "").upper()

        # Collect all matching pattern lists by prefix
        applicable_patterns: list[re.Pattern] = []
        for prefix_len in range(len(code_clean), 0, -1):
            prefix = code_clean[:prefix_len]
            if prefix in _COMPILED_CONDITION_PATTERNS:
                applicable_patterns.extend(_COMPILED_CONDITION_PATTERNS[prefix])

        # Also check dotted prefixes
        for prefix_len in range(len(icd_code), 0, -1):
            prefix = icd_code[:prefix_len]
            if prefix in _COMPILED_CONDITION_PATTERNS:
                applicable_patterns.extend(_COMPILED_CONDITION_PATTERNS[prefix])

        if not applicable_patterns:
            return []

        # Deduplicate patterns by pattern string
        seen_pats: set[str] = set()
        unique_patterns: list[re.Pattern] = []
        for pat in applicable_patterns:
            if pat.pattern not in seen_pats:
                seen_pats.add(pat.pattern)
                unique_patterns.append(pat)

        results: list[tuple[int, int, str, str, float]] = []

        for pat in unique_patterns:
            for m in pat.finditer(note_text):
                match_start = m.start()
                match_end = m.end()

                # Expand to surrounding context for a richer span
                ctx_start = max(0, match_start - self._context_window)
                ctx_end = min(len(note_text), match_end + self._context_window)

                # Snap to sentence / line boundaries if possible
                ctx_start = self._snap_to_boundary_left(note_text, ctx_start, match_start)
                ctx_end = self._snap_to_boundary_right(note_text, match_end, ctx_end)

                span_text = note_text[ctx_start:ctx_end]

                # Determine section
                section_name = self._section_for_offset(sections, match_start)
                boost = _SECTION_SCORE_BOOSTS.get(section_name, 1.0)

                # Base score for regex match: 0.6 (strong signal) * section boost
                score = min(0.60 * boost, 1.0)

                results.append((ctx_start, ctx_end, span_text, section_name, score))

        return results

    # ------------------------------------------------------------------
    # Strategy 3: Abbreviation / synonym matching
    # ------------------------------------------------------------------

    def _match_synonyms(
        self,
        note_text: str,
        icd_description: str,
        sections: list[tuple[str, int, int]],
    ) -> list[tuple[int, int, str, str, float]]:
        """Find spans where medical abbreviations or synonyms of the ICD
        description appear in the note.

        For each significant word in the ICD description, checks whether
        a known abbreviation for it (or a known expansion of abbreviations
        in the note) produces a match.

        Returns
        -------
        list[tuple[int, int, str, str, float]]
            ``(start, end, text, section_name, score)``
        """
        if not icd_description:
            return []

        # Build a set of search terms: the original description words
        # plus any abbreviation expansions and reverse lookups.
        desc_lower = icd_description.lower()
        desc_tokens = set(re.findall(r"[a-z0-9]+", desc_lower))

        # Find abbreviations whose expansions contain words from the description
        search_abbrevs: set[str] = set()
        for abbrev, expansions in ABBREVIATION_MAP.items():
            for exp in expansions:
                exp_tokens = set(re.findall(r"[a-z0-9]+", exp.lower()))
                # If the expansion overlaps significantly with the description
                if desc_tokens and len(desc_tokens & exp_tokens) >= min(2, len(desc_tokens)):
                    search_abbrevs.add(abbrev)
                    break

        # Also check if any description token IS an abbreviation
        for tok in desc_tokens:
            if tok in ABBREVIATION_MAP:
                search_abbrevs.add(tok)

        if not search_abbrevs:
            return []

        results: list[tuple[int, int, str, str, float]] = []

        for abbrev in search_abbrevs:
            # Search for the abbreviation as a whole word in the note
            pat = re.compile(
                r"\b" + re.escape(abbrev) + r"\b",
                re.IGNORECASE,
            )
            for m in pat.finditer(note_text):
                match_start = m.start()
                match_end = m.end()

                # Expand context
                ctx_start = max(0, match_start - self._context_window)
                ctx_end = min(len(note_text), match_end + self._context_window)
                ctx_start = self._snap_to_boundary_left(note_text, ctx_start, match_start)
                ctx_end = self._snap_to_boundary_right(note_text, match_end, ctx_end)

                span_text = note_text[ctx_start:ctx_end]
                section_name = self._section_for_offset(sections, match_start)
                boost = _SECTION_SCORE_BOOSTS.get(section_name, 1.0)

                # Abbreviation matches get a moderate base score
                score = min(0.45 * boost, 1.0)

                results.append((ctx_start, ctx_end, span_text, section_name, score))

            # Also search for the full expansion terms in the note
            for expansion in ABBREVIATION_MAP.get(abbrev, []):
                if len(expansion) < 4:
                    continue  # Skip very short expansions to avoid noise
                exp_pat = re.compile(
                    r"\b" + re.escape(expansion) + r"\b",
                    re.IGNORECASE,
                )
                for m in exp_pat.finditer(note_text):
                    match_start = m.start()
                    match_end = m.end()

                    ctx_start = max(0, match_start - self._context_window)
                    ctx_end = min(len(note_text), match_end + self._context_window)
                    ctx_start = self._snap_to_boundary_left(note_text, ctx_start, match_start)
                    ctx_end = self._snap_to_boundary_right(note_text, match_end, ctx_end)

                    span_text = note_text[ctx_start:ctx_end]
                    section_name = self._section_for_offset(sections, match_start)
                    boost = _SECTION_SCORE_BOOSTS.get(section_name, 1.0)

                    score = min(0.50 * boost, 1.0)

                    results.append((ctx_start, ctx_end, span_text, section_name, score))

        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _section_for_offset(
        self,
        sections: list[tuple[str, int, int]],
        offset: int,
    ) -> str:
        """Return the section name that contains the given character offset."""
        for name, sec_start, sec_end in sections:
            if sec_start <= offset < sec_end:
                return name
        return "Unknown"

    @staticmethod
    def _split_sentences(
        text: str,
    ) -> list[tuple[str, int]]:
        """Split text into sentences with their character offsets.

        Returns ``[(sentence_text, offset_in_text), ...]``.
        """
        # Split on period/newline while preserving offsets
        sentence_re = re.compile(r"[^\n.!?]+(?:[.!?]+|\n|$)")
        results: list[tuple[str, int]] = []
        for m in sentence_re.finditer(text):
            sent = m.group()
            if sent.strip():
                results.append((sent, m.start()))

        # Fallback: if no sentences found, return the whole text
        if not results and text.strip():
            results = [(text, 0)]

        return results

    @staticmethod
    def _snap_to_boundary_left(
        text: str,
        search_from: int,
        must_not_exceed: int,
    ) -> int:
        """Snap ``search_from`` rightward to the nearest sentence/line boundary.

        Looks for a newline, period-space, or start-of-sentence between
        ``search_from`` and ``must_not_exceed``.  Returns the best snap
        point, or ``search_from`` if no boundary is found.
        """
        region = text[search_from:must_not_exceed]
        # Prefer snapping to a newline or period-space
        for pat in ["\n", ". ", "! ", "? "]:
            idx = region.rfind(pat)
            if idx >= 0:
                snap = search_from + idx + len(pat)
                if snap <= must_not_exceed:
                    return snap
        return search_from

    @staticmethod
    def _snap_to_boundary_right(
        text: str,
        must_not_precede: int,
        search_until: int,
    ) -> int:
        """Snap ``search_until`` leftward to the nearest sentence/line boundary.

        Looks for a period, newline, or sentence-ending punctuation between
        ``must_not_precede`` and ``search_until``.
        """
        region = text[must_not_precede:search_until]
        # Prefer snapping to sentence-ending punctuation
        for pat in [".\n", ".\r\n", ". ", "!\n", "?\n"]:
            idx = region.find(pat)
            if idx >= 0:
                snap = must_not_precede + idx + len(pat)
                if snap >= must_not_precede:
                    return snap
        # Snap to a newline
        idx = region.find("\n")
        if idx >= 0:
            return must_not_precede + idx
        return search_until

    @staticmethod
    def _merge_overlapping(
        spans: list[tuple[int, int, str, str, float]],
    ) -> list[tuple[int, int, str, str, float]]:
        """Merge overlapping spans, keeping the highest score for each region.

        Two spans overlap if their character ranges intersect.  When they
        overlap, the one with the higher score is kept.  If the overlap is
        small relative to both spans, both are kept (they may represent
        distinct evidence).
        """
        if not spans:
            return []

        # Sort by start, then by score descending
        sorted_spans = sorted(spans, key=lambda x: (x[0], -x[4]))

        kept: list[tuple[int, int, str, str, float]] = []

        for candidate in sorted_spans:
            c_start, c_end, c_text, c_sec, c_score = candidate
            merged = False

            for i, (k_start, k_end, k_text, k_sec, k_score) in enumerate(kept):
                # Check overlap
                overlap_start = max(c_start, k_start)
                overlap_end = min(c_end, k_end)

                if overlap_start < overlap_end:
                    overlap_len = overlap_end - overlap_start
                    c_len = c_end - c_start
                    k_len = k_end - k_start

                    # Significant overlap: more than 50% of either span
                    if (
                        c_len > 0
                        and k_len > 0
                        and (overlap_len / c_len > 0.5 or overlap_len / k_len > 0.5)
                    ):
                        # Keep the higher-scoring span
                        if c_score > k_score:
                            kept[i] = candidate
                        merged = True
                        break

            if not merged:
                kept.append(candidate)

        return kept

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"SpanProposer("
            f"min_overlap={self._min_token_overlap}, "
            f"ctx_window={self._context_window}, "
            f"max_spans={self._max_spans})"
        )
