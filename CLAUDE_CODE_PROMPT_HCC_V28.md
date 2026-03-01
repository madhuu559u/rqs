# MedInsight RA Training Data Factory — Complete Claude Code Prompt
## Payable HCC V28 Extraction Pipeline (Production-Ready)

---

> **INSTRUCTIONS**: Copy this entire prompt into Claude Code (Opus 4.6). It will build the complete pipeline from scratch.

---

## PROMPT START — COPY EVERYTHING BELOW THIS LINE

---

You are building **MedInsight RA Training Data Factory** — a production-grade pipeline that, given any medical document (clinical note, discharge summary, etc.), extracts:

1. **All Payable CMS-HCC V28 codes** (after hierarchy suppression)
2. **Supporting ICD-10-CM codes per HCC** (audit trail)
3. **RAF score estimate** (optional)

This is a **REDESIGN**. There is an old `icd10_bench/` package in the repo that predicted ICD-10 codes directly — that approach is **WRONG** for payment workflows. Do NOT reuse its logic. You may reference it ONLY for Lambda Cloud infrastructure config if needed.

---

## 0. ENVIRONMENT & CREDENTIALS

Create a `.env` file at the project root with these values:

```env
OPENAI_API_KEY=your-openai-api-key-here
MIMIC_DATA_PATH=
HF_TOKEN=
```

**OpenAI model to use**: `gpt-4o` (best available) for all synthetic generation and LLM-based extraction.
**Fallback model**: `gpt-4o-mini` for high-volume synthetic generation if cost is a concern.

---

## 1. PROJECT STRUCTURE — Create This Exact Layout

```
ra-training-data-factory/
├── .env
├── requirements.txt
├── setup.py
├── README.md
├── pipeline_config.yaml
│
├── hcc_bench_v28/
│   ├── __init__.py
│   ├── config.py                      # Load pipeline_config.yaml + .env
│   ├── utils.py                       # ICD normalization, mapping loaders, section parsing, text cleaning
│   │
│   ├── # ── STAGE 1: Reference Data Acquisition ──
│   ├── acquire_reference_data.py      # Download/build V28 ICD→HCC mapping + hierarchy from CMS sources
│   │
│   ├── # ── STAGE 2: Ground Truth from MIMIC (optional) ──
│   ├── extract_mimic_hcc.py           # Join discharge notes + ICD diagnoses, build raw records
│   │
│   ├── # ── STAGE 3: Label Space Construction ──
│   ├── build_payable_hcc_space.py     # Build payable HCC labels, payable ICD labels, forward mapping
│   │
│   ├── # ── STAGE 4: Hierarchy Engine ──
│   ├── apply_v28_hierarchy.py         # Hierarchy suppression logic (used on BOTH truth and predictions)
│   │
│   ├── # ── STAGE 5: Synthetic Data Generation (OpenAI) ──
│   ├── generate_synthetic_data.py     # Generate ICD-labeled clinical notes via GPT-4o
│   │
│   ├── # ── STAGE 6: Dataset Assembly ──
│   ├── patient_split.py               # Patient-level split (70/15/15, stratified)
│   ├── prepare_datasets.py            # Build train/val/test JSONL with multi-hot labels
│   │
│   ├── # ── STAGE 7: Model Training ──
│   ├── train_tfidf_hcc.py             # Baseline: TF-IDF + OneVsRest LogReg
│   ├── train_transformer_hcc.py       # Strong: Clinical transformer with long-context handling
│   │
│   ├── # ── STAGE 8: Evaluation ──
│   ├── evaluate_hcc.py                # HCC-level metrics, hierarchy violations, evidence validity
│   │
│   ├── # ── STAGE 9: Inference Engine (Production) ──
│   ├── predict.py                     # Given any medical text → payable HCCs + ICD evidence
│   ├── predict_openai.py              # LLM-based extraction using GPT-4o (zero-shot / few-shot)
│   │
│   ├── # ── Orchestrator ──
│   ├── run_all.py                     # End-to-end pipeline runner
│   │
│   └── prompts/
│       ├── extraction_system.txt      # System prompt for GPT-4o HCC extraction
│       ├── synthetic_generation.txt   # System prompt for synthetic note generation
│       └── few_shot_examples.json     # Few-shot examples for extraction
│
├── data/
│   ├── reference/
│   │   ├── v28_icd_to_hcc.csv         # ICD-10 → HCC mapping (is_payment_hcc flag)
│   │   ├── v28_hcc_hierarchy.json     # Hierarchy suppression rules
│   │   ├── v28_hcc_labels.json        # {hcc_code: label_description}
│   │   ├── v28_coefficients.json      # RAF coefficients (optional)
│   │   └── icd10cm_codes_2026.csv     # Full ICD-10-CM code list
│   │
│   ├── hcc_bench_v28/
│   │   ├── mimic_raw.jsonl            # Raw MIMIC records (if MIMIC enabled)
│   │   ├── synthetic_raw.jsonl        # Synthetic records
│   │   ├── label_spaces/
│   │   │   ├── payable_hcc_labels.json
│   │   │   ├── payable_icd_labels.json
│   │   │   └── icd_to_hcc_payable.json
│   │   ├── splits/
│   │   │   └── patient_split.json
│   │   └── datasets/
│   │       ├── hcc_train.jsonl
│   │       ├── hcc_val.jsonl
│   │       ├── hcc_test.jsonl
│   │       └── dataset_stats.json
│   │
│   └── mimic/                         # MIMIC-IV files (if available)
│       ├── discharge.csv.gz
│       ├── diagnoses_icd.csv.gz
│       └── d_icd_diagnoses.csv.gz
│
├── models/
│   └── hcc_bench_v28/
│       ├── tfidf_hcc/
│       │   ├── vectorizer.pkl
│       │   ├── classifier.pkl
│       │   ├── mlb.pkl
│       │   ├── optimal_thresholds.npy
│       │   └── results.json
│       ├── transformer_hcc/
│       │   ├── model/
│       │   ├── thresholds.npy
│       │   ├── label_mapping.json
│       │   └── training_history.json
│       └── results/
│           ├── all_results.json
│           ├── comparison_report.html
│           └── error_analysis.json
│
└── tests/
    ├── test_hierarchy.py
    ├── test_label_space.py
    ├── test_predict.py
    └── test_synthetic_quality.py
```

---

## 2. REQUIREMENTS.TXT

```
# Core
python-dotenv>=1.0.0
pyyaml>=6.0
pandas>=2.0
numpy>=1.24
tqdm>=4.65
requests>=2.31
jsonlines>=4.0

# OpenAI
openai>=1.40.0

# ML - Training
scikit-learn>=1.3
scipy>=1.11
joblib>=1.3

# ML - Transformer
torch>=2.1
transformers>=4.36
datasets>=2.16
accelerate>=0.25

# Evaluation
matplotlib>=3.8
seaborn>=0.13

# Data quality
rapidfuzz>=3.5        # deduplication

# Optional: MIMIC processing
# pyarrow>=14.0

# HuggingFace (optional)
huggingface-hub>=0.20
```

---

## 3. PIPELINE_CONFIG.YAML

Create `pipeline_config.yaml` at the project root:

```yaml
version: "2.0.0"
model_version: "CMS-HCC-V28-PY2026"
project: "MedInsight RA Training Data Factory"

# ── Paths ──────────────────────────────────────────
paths:
  reference_dir: "data/reference"
  mimic_dir: "data/mimic"
  output_dir: "data/hcc_bench_v28"
  models_dir: "models/hcc_bench_v28"
  checkpoint_file: "data/hcc_bench_v28/checkpoint.json"

# ── MIMIC-IV (optional — disabled by default) ─────
mimic:
  enabled: false
  discharge_file: "discharge.csv.gz"
  diagnoses_file: "diagnoses_icd.csv.gz"
  icd_descriptions_file: "d_icd_diagnoses.csv.gz"
  icd_version_filter: 10
  min_note_length: 200

# ── OpenAI Configuration ──────────────────────────
openai:
  extraction_model: "gpt-4o"
  synthetic_model: "gpt-4o"
  fallback_model: "gpt-4o-mini"
  temperature_extraction: 0.1          # Low temp for deterministic extraction
  temperature_synthetic: 0.85          # Higher temp for diverse synthetic notes
  max_tokens_extraction: 4096
  max_tokens_synthetic: 2048
  max_retries: 5
  base_backoff_seconds: 2
  rate_limit:
    requests_per_minute: 500
    tokens_per_minute: 800000

# ── Synthetic Data Generation ─────────────────────
synthetic:
  enabled: true
  # Per-HCC allocation
  examples_per_hcc_tier1: 15           # High-frequency HCCs
  examples_per_hcc_tier2: 15           # Medium-frequency HCCs
  examples_per_hcc_tier3: 20           # Low-frequency / rare HCCs (boosted)
  multilabel_per_hcc: 20               # Multi-label combo examples per HCC
  negative_ratio: 0.15                 # 15% negative examples (no payable HCC)
  max_codes_per_hcc: 50                # Cap ICD codes sampled per HCC group
  max_workers: 15                      # Concurrent API threads
  batch_size: 10                       # Examples per API call
  # Note style distribution
  style_distribution:
    discharge_summary: 0.30
    assessment_plan: 0.30
    soap_note: 0.20
    progress_note: 0.15
    chart_note: 0.05
  # Quality filters
  min_text_length: 50
  max_text_length: 3000
  dedup_similarity_threshold: 0.85

# ── Label Space ───────────────────────────────────
labels:
  primary: "payable_hcc"               # Primary KPI
  secondary: "payable_icd"             # Audit trail / auxiliary
  min_examples_per_label: 5            # Minimum examples in train for a label to be active

# ── Dataset Assembly ──────────────────────────────
assembly:
  split_ratios:
    train: 0.70
    val: 0.15
    test: 0.15
  stratify_by: "most_common_hcc"
  include_negatives: true              # Keep examples with 0 payable HCCs

# ── TF-IDF Baseline ──────────────────────────────
tfidf:
  text_field: "sections_concat"        # "full_text" or "sections_concat"
  max_features: 50000
  ngram_range: [1, 2]
  min_df: 3
  max_df: 0.95
  classifier: "logistic_regression"
  C: 1.0
  max_iter: 1000
  threshold_optimization: true         # Per-label threshold on validation
  class_weight: "balanced"

# ── Transformer Model ────────────────────────────
transformer:
  model_name: "emilyalsentzer/Bio_ClinicalBERT"
  # Long-context handling
  strategy: "chunking_pooling"         # "chunking_pooling" or "longformer"
  chunk_size: 512
  chunk_overlap: 64
  pooling: "max"                       # "max", "mean", or "attention"
  # Training
  epochs: 10
  batch_size: 8
  learning_rate: 2.0e-5
  warmup_ratio: 0.1
  weight_decay: 0.01
  pos_weight_cap: 10.0                 # Cap for BCEWithLogitsLoss pos_weight
  gradient_accumulation_steps: 4
  fp16: true
  # Evaluation
  eval_steps: 500
  save_best_model: true
  metric_for_best: "micro_f1"

# ── Evaluation ────────────────────────────────────
evaluation:
  primary_metrics: ["micro_f1", "macro_f1", "precision", "recall"]
  p_at_k: [5, 8, 15]
  report_hierarchy_violations: true
  report_evidence_validity: true
  report_payment_errors: true          # FP/FN breakdown for payable HCCs

# ── Infrastructure ────────────────────────────────
infrastructure:
  device: "auto"                       # "auto", "cuda", "cpu"
  num_workers: 4
  seed: 42
  log_level: "INFO"
```

---

## 4. STAGE-BY-STAGE IMPLEMENTATION INSTRUCTIONS

### STAGE 1: `acquire_reference_data.py` — Build V28 Reference Files

This is the **MOST CRITICAL** stage. Without correct reference data, everything downstream is wrong.

**What this script must do:**

1. **Build `data/reference/v28_icd_to_hcc.csv`** — The master ICD-10-CM to HCC mapping with columns:
   - `icd10_code` (string, no dots — e.g., "E1165" not "E11.65")
   - `cc_number` (int — the CC/HCC number)
   - `hcc_code` (string — e.g., "HCC37", "HCC18")
   - `cc_label` (string — human-readable description)
   - `is_payment_hcc` (int — 1 if this CC is a payment HCC in V28, 0 otherwise)

2. **Build `data/reference/v28_hcc_hierarchy.json`** — Hierarchy suppression rules:
   ```json
   {
     "description": "CMS-HCC V28 Hierarchy — higher-ranked HCC suppresses lower in same group",
     "version": "V28-PY2026",
     "groups": {
       "Diabetes": {
         "ordered_hccs": ["HCC37", "HCC38"],
         "description": "Diabetes with chronic complications suppresses without"
       },
       "Liver": {
         "ordered_hccs": ["HCC48", "HCC49"],
         "description": "Severe liver disease suppresses moderate"
       }
       // ... ALL V28 hierarchy groups
     }
   }
   ```

3. **Build `data/reference/v28_hcc_labels.json`** — Human-readable labels for all payment HCCs:
   ```json
   {
     "HCC1": "HIV/AIDS",
     "HCC2": "Septicemia, Sepsis, Systemic Inflammatory Response Syndrome/Shock",
     // ... all V28 payment HCCs
   }
   ```

**HOW TO BUILD THESE — Use multiple sources in priority order:**

**Source 1 (Primary): CMS Model Software**
- CMS publishes the official V28 model software annually
- URL pattern: `https://www.cms.gov/medicare/health-plans/medicareadvtgspecratestats/risk-adjustors/model-software/cms-hcc-risk-adjustment-model-software`
- The model software zip contains SAS files with:
  - `ICD10_mappings` — ICD to CC mappings
  - `V28_Hierarchies` — hierarchy rules
  - `V28_Labels` — CC/HCC descriptions
  - `V28_HCC_list` — which CCs are payment HCCs

**Source 2 (Fallback): Build from known V28 specification**
- If CMS download fails, use the V28 specification which is well-documented
- The V28 model has **115 payment HCCs** (CCs that are used in payment)
- Use the `hccinfhir` Python package or similar open-source V28 implementation

**Source 3 (Fallback): Hard-code from official CMS documentation**
- The complete V28 mapping is published in the Federal Register
- Hard-code the hierarchy groups — there are approximately 30-35 hierarchy groups in V28

**Implementation approach:**
```python
"""acquire_reference_data.py

Strategy:
1. Try to download CMS model software and parse SAS/CSV files
2. If download fails, try hccinfhir package
3. If that fails, use hard-coded V28 specification (complete and verified)
4. ALWAYS validate the output:
   - Must have >= 100 payment HCCs (V28 has ~115)
   - Must have >= 9,000 ICD-10 codes mapping to payment HCCs
   - Must have >= 25 hierarchy groups
   - Every HCC in hierarchy must exist in payment HCC list
"""
```

**CRITICAL V28 HIERARCHY GROUPS — Include ALL of these (this is the official V28 hierarchy):**

```python
V28_HIERARCHY = {
    # Format: group_name -> ordered list where first suppresses second, etc.
    "HIV": ["HCC1"],  # No hierarchy, just one HCC
    "Sepsis_Shock": ["HCC2"],
    "Cancer_Blood": ["HCC8", "HCC9", "HCC10", "HCC11", "HCC12"],
    "Diabetes": ["HCC37", "HCC38"],
    "Liver": ["HCC48", "HCC49"],
    "Intestinal_Obstruction": ["HCC50"],
    "Musculoskeletal_Bone": ["HCC51", "HCC52"],
    "Blood_Immune": ["HCC62", "HCC63"],
    "Psychiatric": ["HCC102", "HCC103"],
    "Spinal_Cord": ["HCC68", "HCC69"],
    "SCI_Paraplegia": ["HCC70", "HCC71", "HCC72", "HCC73"],
    "Brain_Injury": ["HCC74", "HCC75"],
    "Cerebral_Palsy": ["HCC76", "HCC77"],
    "Myasthenia_Muscular": ["HCC78", "HCC79"],
    "Seizures": ["HCC80", "HCC82"],
    "Fibros_Lung": ["HCC83", "HCC84"],
    "Asthma_COPD": ["HCC85", "HCC86", "HCC87", "HCC88"],
    "Heart_Failure": ["HCC221", "HCC222", "HCC223", "HCC224", "HCC225", "HCC226"],
    "Acute_MI": ["HCC221", "HCC222", "HCC223", "HCC224", "HCC225", "HCC226"],
    "Vascular": ["HCC238", "HCC239"],
    "Stroke": ["HCC99", "HCC100"],
    "Kidney": ["HCC326", "HCC327", "HCC328"],
    "Amputation": ["HCC110", "HCC111", "HCC112"],
    "Skin_Ulcer": ["HCC379", "HCC380", "HCC381"],
    "Pressure_Ulcer": ["HCC385", "HCC386", "HCC387", "HCC388"],
    # NOTE: The above is ILLUSTRATIVE. You MUST use the ACTUAL CMS V28 hierarchy.
    # Parse from CMS model software for the authoritative list.
}
```

**IMPORTANT**: The hierarchy list above is illustrative/approximate. The script MUST attempt to parse the actual CMS model software first. Only fall back to hard-coded values if parsing fails, and log a WARNING that manual verification is needed.

**Validation function (MUST run):**
```python
def validate_reference_data(icd_to_hcc_df, hierarchy, hcc_labels):
    """Validate reference data completeness."""
    payment_hccs = set(icd_to_hcc_df[icd_to_hcc_df['is_payment_hcc'] == 1]['hcc_code'].unique())
    
    assert len(payment_hccs) >= 100, f"Too few payment HCCs: {len(payment_hccs)}, expected >= 100"
    
    payable_icds = icd_to_hcc_df[icd_to_hcc_df['is_payment_hcc'] == 1]['icd10_code'].nunique()
    assert payable_icds >= 5000, f"Too few payable ICDs: {payable_icds}, expected >= 5000"
    
    hierarchy_hccs = set()
    for group in hierarchy['groups'].values():
        for hcc in group['ordered_hccs']:
            hierarchy_hccs.add(hcc)
    
    orphan_hier = hierarchy_hccs - payment_hccs
    if orphan_hier:
        logging.warning(f"Hierarchy references non-payment HCCs: {orphan_hier}")
    
    for hcc in payment_hccs:
        assert hcc in hcc_labels, f"Payment HCC {hcc} missing from labels"
    
    logging.info(f"✅ Reference data validated: {len(payment_hccs)} payment HCCs, "
                 f"{payable_icds} payable ICDs, {len(hierarchy['groups'])} hierarchy groups")
```

---

### STAGE 2: `extract_mimic_hcc.py` — MIMIC Ground Truth (Optional)

**Skip if MIMIC is not available** (controlled by `mimic.enabled` in config).

```python
"""
extract_mimic_hcc.py

If MIMIC-IV data is available:
1. Load discharge.csv.gz → get (hadm_id, subject_id, text)
2. Load diagnoses_icd.csv.gz → get (hadm_id, icd_code, icd_version)
3. Filter to ICD-10 only (icd_version == 10)
4. Join by hadm_id
5. Keep longest note per hadm_id
6. Extract sections from note text:
   - "Discharge Diagnoses" or "Discharge Diagnosis"
   - "Assessment and Plan" or "Assessment/Plan"
   - "Hospital Course" or "Brief Hospital Course"
   Use regex: r'(?:^|\n)\s*(?:DISCHARGE DIAGNOS[IE]S?|...)\s*[:\n]'
7. Store subject_id for patient-level splitting
8. Filter notes < min_note_length (config)
9. Output: data/hcc_bench_v28/mimic_raw.jsonl

Record schema:
{
  "id": "mimic_{subject_id}_{hadm_id}",
  "subject_id": int,
  "hadm_id": int,
  "text": str,                    # Full discharge note
  "sections": {
    "discharge_diagnoses": str | null,
    "assessment_plan": str | null,
    "hospital_course": str | null
  },
  "icd10_codes": [str],          # From MIMIC diagnoses table
  "source": "mimic"
}
"""
```

---

### STAGE 3: `build_payable_hcc_space.py` — Label Space Construction

```python
"""
build_payable_hcc_space.py

Load v28_icd_to_hcc.csv and produce:

1. data/hcc_bench_v28/label_spaces/payable_hcc_labels.json
   {
     "HCC1": 0,
     "HCC2": 1,
     ...
     "idx_to_hcc": {"0": "HCC1", "1": "HCC2", ...},
     "num_labels": 115
   }

2. data/hcc_bench_v28/label_spaces/payable_icd_labels.json
   {
     "A0221": 0,
     "A0222": 1,
     ...
     "idx_to_icd": {...},
     "num_labels": N
   }

3. data/hcc_bench_v28/label_spaces/icd_to_hcc_payable.json
   {
     "E1165": ["HCC37"],
     "E1122": ["HCC37"],
     "I5021": ["HCC221"],
     ...
   }
   This is the FORWARD mapping: ICD → list of payable HCCs.
   Only includes ICDs where is_payment_hcc == 1.

CRITICAL: ICD codes must be normalized — no dots, uppercase, stripped.
"""
```

---

### STAGE 4: `apply_v28_hierarchy.py` — Hierarchy Suppression Engine

```python
"""
apply_v28_hierarchy.py

THE MOST CRITICAL LOGIC IN THE ENTIRE PIPELINE.

This module provides:

    apply_hierarchy(hcc_set: Set[str], hierarchy: dict) -> Set[str]

Given a set of raw payable HCCs, apply CMS V28 hierarchy rules:
- For each hierarchy group, if multiple HCCs from that group are present,
  keep ONLY the highest-ranked (first in ordered_hccs list)
- Remove (suppress) all lower-ranked HCCs in that group

This function MUST be applied to:
1. Ground truth labels (during dataset preparation)
2. Model predictions (during evaluation and inference)

If you skip this, the system will OVER-COUNT conditions and fail payment-grade validation.

Example:
    hierarchy group "Diabetes": ["HCC37", "HCC38"]
    If patient has both HCC37 and HCC38 → keep only HCC37 (it suppresses HCC38)

Also provide:
    get_suppressed_hccs(hcc_set, hierarchy) -> dict
    Returns {suppressed_hcc: suppressed_by_hcc} for audit trail

Implementation:
"""

def apply_hierarchy(hcc_set: set, hierarchy: dict) -> set:
    """Apply V28 hierarchy suppression. Returns final payable HCC set."""
    final = set(hcc_set)  # Copy
    for group_name, group_info in hierarchy['groups'].items():
        ordered = group_info['ordered_hccs']
        present = [h for h in ordered if h in final]
        if len(present) > 1:
            # Keep only the highest-ranked (first in list)
            keeper = present[0]
            for suppressed in present[1:]:
                final.discard(suppressed)
    return final

def get_hierarchy_violations(pred_hccs: set, hierarchy: dict) -> list:
    """Check if prediction contains HCCs that should have been suppressed."""
    violations = []
    for group_name, group_info in hierarchy['groups'].items():
        ordered = group_info['ordered_hccs']
        present = [h for h in ordered if h in pred_hccs]
        if len(present) > 1:
            violations.append({
                'group': group_name,
                'present': present,
                'should_keep': present[0],
                'should_suppress': present[1:]
            })
    return violations
```

---

### STAGE 5: `generate_synthetic_data.py` — OpenAI Synthetic Generation

**THIS IS THE PRIMARY DATA SOURCE** (since MIMIC may not be available).

```python
"""
generate_synthetic_data.py

Generate synthetic clinical notes using GPT-4o that are labeled at the ICD-10 level,
then forward-mapped to payable HCCs.

CRITICAL RULES:
1. ALL synthetic data is labeled at the ICD-10 level FIRST
2. ICDs are then forward-mapped to payable HCCs using v28_icd_to_hcc.csv
3. NEVER generate data labeled only at HCC level and reverse-map to ICD
   (HCC→ICD is one-to-many and will fabricate ICD evidence = label poisoning)
4. Only ICDs from the payable ICD set are used
5. Every synthetic example is tagged source="synthetic"
6. Synthetic data goes into TRAIN only, never test

GENERATION STRATEGY:

Phase 1: Single-HCC examples
- For each payable HCC:
  - Sample N ICD codes that map to this HCC (from icd_to_hcc_payable.json)
  - For each sampled ICD:
    - Generate a clinical note that clearly documents the condition
    - The note's ground truth is: icd10_codes=[sampled_ICD], which maps to this HCC

Phase 2: Multi-label examples (comorbidity patterns)
- For each payable HCC:
  - Sample 2-4 co-occurring HCCs based on realistic comorbidity patterns
  - For each combo: sample 1 ICD per HCC
  - Generate a note documenting all conditions
  - Ground truth: multiple ICDs mapping to multiple HCCs

Phase 3: Negative examples
- Generate notes with conditions that do NOT map to any payable HCC
- Common non-payable conditions: routine check-ups, minor acute conditions,
  resolved conditions, screening visits
- Ground truth: icd10_codes=[non-payable ICDs], payable_hccs=[]

Phase 4: Hard negatives (tricky)
- Generate notes where conditions are mentioned but not currently active
- "History of" or "family history of" conditions that are NOT codeable
- Conditions that are close to but don't meet criteria for a payable HCC
- This trains the model to avoid false positives

NOTE STYLE TEMPLATES:
Use the style_distribution from config to vary note formats:
- discharge_summary: Full discharge summary format
- assessment_plan: Assessment & Plan section only
- soap_note: SOAP format
- progress_note: Daily progress note
- chart_note: Brief chart note

OPENAI API CALL STRUCTURE:

System prompt for generation:
"""

SYNTHETIC_SYSTEM_PROMPT = """You are a clinical documentation specialist generating realistic medical notes for ML training.

TASK: Generate a clinical note that documents the following medical conditions. The note must contain enough clinical detail that a trained coder could assign the specified ICD-10-CM codes.

RULES:
1. Write in the style specified (discharge summary, SOAP note, etc.)
2. Include realistic clinical details: vital signs, lab values, medications, exam findings
3. Use medical terminology naturally — don't just list diagnosis names
4. Include some incidental findings that are NOT the target conditions (adds realism)
5. Do NOT include ICD codes in the note text
6. Vary patient demographics (age, sex, comorbidities)
7. Include both positive findings (supporting the diagnosis) and relevant negatives
8. Notes should be 150-800 words depending on style
9. Make the clinical reasoning clear but natural

FORMAT: Return ONLY the clinical note text. No preamble, no metadata."""

"""
For each generation call, the USER prompt should specify:
- Target ICD codes (with descriptions)
- Note style
- Any specific clinical scenario constraints

Example user prompt:
"Generate a discharge_summary style clinical note for a patient with:
- E11.65 (Type 2 diabetes mellitus with hyperglycemia)
- I50.22 (Chronic systolic heart failure)
Include realistic clinical context, medications, and relevant findings."

After generation:
1. Validate note quality (length, medical terminology check)
2. Assign labels:
   - icd10_codes: the ICD codes specified in the prompt
   - payable_hccs_raw: forward-map ICDs → HCCs
   - payable_hccs_final: apply hierarchy
   - hcc_to_icd: build evidence mapping
3. Deduplicate using text similarity (rapidfuzz)
4. Save to data/hcc_bench_v28/synthetic_raw.jsonl

Record schema (same as MIMIC raw):
{
  "id": "synth_{hcc}_{idx}",
  "subject_id": hash-based pseudo-ID for splitting,
  "text": str,
  "sections": {extracted if structured},
  "icd10_codes": [str],
  "target_hccs": [str],          # What HCCs we intended to generate for
  "source": "synthetic",
  "note_style": str,
  "generation_model": "gpt-4o"
}

CONCURRENCY:
Use ThreadPoolExecutor with max_workers from config.
Implement exponential backoff on rate limit errors.
Use a progress bar (tqdm) showing HCC coverage.

COVERAGE TRACKING:
After generation, report:
- Number of examples per HCC
- HCCs with < min_examples_per_label
- Percentage of multi-label examples
- Percentage of negative examples
"""
```

---

### STAGE 6: Dataset Assembly

#### `patient_split.py`

```python
"""
patient_split.py

Split by subject_id (patient-level) to prevent leakage.
- For synthetic data, use the hash-based pseudo subject_id
- For MIMIC data, use actual subject_id

Split: 70% train / 15% val / 15% test
Stratify by patient's most common payable HCC (after hierarchy)
  - If no payable HCC, stratify label = "none"

Output: data/hcc_bench_v28/splits/patient_split.json
{
  "train_subjects": [...],
  "val_subjects": [...],
  "test_subjects": [...],
  "split_stats": {
    "train": {"n_subjects": N, "n_examples": N},
    "val": {...},
    "test": {...}
  }
}

Verify: NO subject_id overlap between splits.
If MIMIC is enabled and mimic_to_test_only is true, put ALL MIMIC examples in test.
"""
```

#### `prepare_datasets.py`

```python
"""
prepare_datasets.py

For each record in each split:

1. Load raw record (MIMIC or synthetic)
2. Map icd10_codes → payable_hccs_raw using icd_to_hcc_payable.json
3. Build hcc_to_icd evidence dict: {hcc: [icd_codes_that_mapped_to_it]}
4. Apply hierarchy → payable_hccs_final
5. Build multi-hot vectors:
   - y_hcc: vector of length num_payable_hccs, 1 for each final payable HCC present
   - y_icd: vector of length num_payable_icds, 1 for each payable ICD present (auxiliary)
6. Build text field:
   - If config text_field == "full_text": use full note text
   - If config text_field == "sections_concat": concatenate available sections
     (discharge_diagnoses + assessment_plan + hospital_course)
     Fall back to full text if sections are empty

Output record schema:
{
  "id": str,
  "subject_id": int,
  "hadm_id": int | null,
  "text": str,                           # Processed text for model input
  "text_field_used": str,                 # "full_text" or "sections_concat"
  "source": "mimic" | "synthetic",
  
  "true_icd10_codes": [str],             # Raw ICD-10 codes
  "true_payable_hccs_raw": [str],        # Before hierarchy
  "true_payable_hccs_final": [str],      # After hierarchy (PRIMARY LABELS)
  "true_hcc_to_icd": {str: [str]},       # Evidence mapping
  
  "y_hcc": [int],                        # Multi-hot vector (primary)
  "y_icd": [int],                        # Multi-hot vector (auxiliary)
  
  "num_payable_hccs_raw": int,
  "num_payable_hccs_final": int,
  "hierarchy_suppressions": int           # How many HCCs were suppressed
}

Also output dataset_stats.json:
{
  "total_examples": N,
  "train_examples": N,
  "val_examples": N,
  "test_examples": N,
  "total_patients": N,
  "num_payable_hcc_labels": N,
  "num_payable_icd_labels": N,
  "avg_hccs_per_example_raw": float,
  "avg_hccs_per_example_final": float,
  "avg_hierarchy_suppressions": float,
  "negative_example_pct": float,
  "source_distribution": {"mimic": N, "synthetic": N},
  "hcc_frequency_distribution": {hcc: count},
  "label_coverage": {
    "hccs_with_min_5_examples": N,
    "hccs_with_zero_examples": [list]
  }
}
"""
```

---

### STAGE 7: Model Training

#### `train_tfidf_hcc.py` — Baseline

```python
"""
train_tfidf_hcc.py

BASELINE MODEL: TF-IDF + OneVsRest Logistic Regression

Why this baseline:
- No truncation issues (handles full-length notes)
- Fast to train and iterate
- Strong baseline for clinical text (often competitive with transformers on long docs)

Implementation:
1. Load train/val datasets
2. Extract text field
3. Fit TF-IDF vectorizer on train text:
   - max_features: 50000
   - ngram_range: (1, 2)
   - min_df: 3, max_df: 0.95
   - sublinear_tf: True
4. Transform train and val text
5. Fit OneVsRestClassifier(LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced'))
   on train with y_hcc labels
6. Per-label threshold optimization on validation:
   - For each HCC label:
     - Get predicted probabilities on val
     - Compute precision-recall curve
     - Select threshold that maximizes F1 (or F0.5 for precision-biased)
     - If no positive examples in val, use default 0.5
7. Save:
   - models/hcc_bench_v28/tfidf_hcc/vectorizer.pkl
   - models/hcc_bench_v28/tfidf_hcc/classifier.pkl
   - models/hcc_bench_v28/tfidf_hcc/label_binarizer.pkl
   - models/hcc_bench_v28/tfidf_hcc/optimal_thresholds.npy
   - models/hcc_bench_v28/tfidf_hcc/results.json (val performance)

Logging: Print per-epoch and final validation metrics.
"""
```

#### `train_transformer_hcc.py` — Strong Model

```python
"""
train_transformer_hcc.py

STRONG MODEL: Clinical Transformer with Long-Context Handling

Default: Bio_ClinicalBERT with chunking+pooling
Alternative: Any long-context clinical model

CHUNKING + POOLING STRATEGY (handles notes >> 512 tokens):
1. Tokenize full note
2. Split into chunks of chunk_size tokens with chunk_overlap overlap
3. Run each chunk through the encoder
4. Pool chunk representations:
   - "max": element-wise max over all chunk [CLS] embeddings
   - "mean": mean of all chunk [CLS] embeddings
   - "attention": learned attention weights over chunks
5. Classification head on pooled representation

Model architecture:
  class ChunkedClinicalBERT(nn.Module):
      def __init__(self, model_name, num_labels, chunk_size, pooling):
          self.encoder = AutoModel.from_pretrained(model_name)
          self.dropout = nn.Dropout(0.1)
          self.classifier = nn.Linear(hidden_size, num_labels)
      
      def forward(self, input_ids, attention_mask):
          # input_ids shape: (batch, num_chunks, chunk_size)
          # Process each chunk, pool, classify
          ...

Loss: BCEWithLogitsLoss
- Compute pos_weight per label: (num_neg / num_pos) capped at pos_weight_cap
- This handles class imbalance without overweighting rare labels

Training loop:
1. Train for N epochs
2. Evaluate on val every eval_steps
3. Save best model by micro_f1
4. After training: per-label threshold optimization on val (same as TF-IDF)

Save:
- models/hcc_bench_v28/transformer_hcc/model/ (full model)
- models/hcc_bench_v28/transformer_hcc/thresholds.npy
- models/hcc_bench_v28/transformer_hcc/label_mapping.json
- models/hcc_bench_v28/transformer_hcc/training_history.json

If GPU is not available, skip transformer training with a warning (don't error).
"""
```

---

### STAGE 8: `evaluate_hcc.py` — Evaluation

```python
"""
evaluate_hcc.py

Evaluate BOTH models on the TEST set.

For each model:
1. Load model + thresholds
2. For each test example:
   a. Get predicted probabilities
   b. Apply per-label thresholds → predicted HCC set (raw)
   c. Apply hierarchy suppression → predicted HCC set (final)
   d. Build predicted hcc_to_icd evidence (from ICD auxiliary head or mapping)

3. Compute metrics on FINAL (post-hierarchy) predictions vs FINAL truth:

   PRIMARY METRICS:
   - micro F1, macro F1
   - micro precision, micro recall
   - macro precision, macro recall
   - weighted F1 (weighted by HCC frequency in test)

   RANKING METRICS:
   - Precision@k for k in [5, 8, 15]
   - Recall@k for k in [5, 8, 15]

   PAYMENT-CRITICAL ERROR BREAKDOWN:
   - Count of false positive payable HCCs (over-coding risk)
   - Count of false negative payable HCCs (under-coding risk)
   - Top-10 most frequently missed HCCs
   - Top-10 most frequently over-predicted HCCs

   HIERARCHY VIOLATION RATE:
   - % of test predictions containing hierarchy violations
   - List of most common violation groups

   EVIDENCE VALIDITY:
   - % of predicted HCCs where at least 1 predicted ICD maps to that HCC
   - Average evidence coverage per HCC

4. Generate outputs:
   - models/hcc_bench_v28/results/all_results.json
     {
       "tfidf": {metrics...},
       "transformer": {metrics...},
       "comparison": {deltas...}
     }
   - models/hcc_bench_v28/results/comparison_report.html
     Rendered HTML with tables and charts comparing models
   - models/hcc_bench_v28/results/error_analysis.json
     Per-HCC error breakdown
"""
```

---

### STAGE 9: Production Inference

#### `predict.py` — ML Model Inference

```python
"""
predict.py

Production inference: given raw medical text, extract payable HCCs.

Usage:
  from hcc_bench_v28.predict import HCCPredictor
  
  predictor = HCCPredictor(model_type="tfidf")  # or "transformer"
  result = predictor.predict("Patient presents with uncontrolled type 2 diabetes...")
  
  print(result)
  # {
  #   "payable_hccs_final": ["HCC37"],
  #   "hcc_to_icd_evidence": {"HCC37": ["E1165"]},
  #   "payable_hccs_raw": ["HCC37"],
  #   "hierarchy_suppressions": [],
  #   "confidence_scores": {"HCC37": 0.92},
  #   "all_probabilities": {"HCC1": 0.01, "HCC2": 0.03, ...}
  # }

class HCCPredictor:
    def __init__(self, model_type="tfidf", model_dir=None):
        # Load model, thresholds, label mappings, hierarchy
        ...
    
    def predict(self, text: str) -> dict:
        # 1. Preprocess text
        # 2. Get probabilities from model
        # 3. Apply thresholds → raw HCC set
        # 4. Apply hierarchy → final HCC set
        # 5. Build evidence mapping
        # 6. Return structured result
        ...
    
    def predict_batch(self, texts: list) -> list:
        ...
"""
```

#### `predict_openai.py` — LLM-Based Extraction (GPT-4o)

```python
"""
predict_openai.py

LLM-based HCC extraction using GPT-4o.
This is the PRIMARY PRODUCTION INFERENCE METHOD for MedInsight.

Why: GPT-4o has deep medical knowledge and can extract conditions + assign ICD codes
without training data. This serves as both:
- A strong zero-shot/few-shot baseline
- The actual production extraction engine

Usage:
  from hcc_bench_v28.predict_openai import OpenAIHCCExtractor
  
  extractor = OpenAIHCCExtractor()
  result = extractor.extract("Patient presents with uncontrolled type 2 diabetes...")

Implementation:
"""

EXTRACTION_SYSTEM_PROMPT = '''You are a certified medical coder and CMS-HCC risk adjustment specialist.

TASK: Analyze the provided clinical documentation and extract ALL conditions that are:
1. Documented as current, active conditions (not historical/resolved)
2. Supported by clinical evidence in the note
3. Mappable to ICD-10-CM codes that are valid for CMS-HCC V28 risk adjustment

For each condition found, provide:
- The condition description
- The most specific applicable ICD-10-CM code
- The clinical evidence from the note supporting this code
- The CMS-HCC V28 category it maps to (if any)

CODING RULES:
- Code to the highest level of specificity supported by documentation
- Do NOT code "history of" conditions unless they are chronic/ongoing
- Do NOT code suspected/ruled-out conditions
- Do NOT code conditions that are only mentioned in family history
- Laterality must be documented to code laterality-specific codes
- Diabetes type and complications must be explicitly documented
- Heart failure class/type must be documented (systolic vs diastolic vs combined)
- CKD stage must be documented
- Code all documented chronic conditions that are being managed/monitored/treated

OUTPUT FORMAT (strict JSON):
{
  "conditions": [
    {
      "description": "Type 2 diabetes mellitus with diabetic chronic kidney disease",
      "icd10_code": "E11.22",
      "hcc_code": "HCC37",
      "hcc_description": "Diabetes with Chronic Complications",
      "clinical_evidence": "HbA1c 8.2%, on metformin and insulin, eGFR 42 with proteinuria",
      "confidence": "high"
    }
  ],
  "negative_findings": [
    "No evidence of active malignancy",
    "Heart failure not documented"
  ]
}

Be thorough but precise. Missing a real condition is as bad as fabricating one.'''

"""
class OpenAIHCCExtractor:
    def __init__(self, model="gpt-4o", temperature=0.1):
        self.client = OpenAI()
        self.model = model
        self.temperature = temperature
        # Load reference data
        self.icd_to_hcc = load_icd_to_hcc_payable()
        self.hierarchy = load_hierarchy()
        self.hcc_labels = load_hcc_labels()
    
    def extract(self, text: str, few_shot: bool = True) -> dict:
        messages = [{"role": "system", "content": EXTRACTION_SYSTEM_PROMPT}]
        
        if few_shot:
            # Add 2-3 few-shot examples from prompts/few_shot_examples.json
            examples = load_few_shot_examples()
            for ex in examples:
                messages.append({"role": "user", "content": ex['note']})
                messages.append({"role": "assistant", "content": json.dumps(ex['extraction'])})
        
        messages.append({"role": "user", "content": f"Extract all HCC-relevant conditions from this clinical note:\n\n{text}"})
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=4096,
            response_format={"type": "json_object"}
        )
        
        raw_output = json.loads(response.choices[0].message.content)
        
        # Post-process:
        # 1. Validate ICD codes against reference
        # 2. Map validated ICDs → payable HCCs
        # 3. Apply hierarchy suppression
        # 4. Build final result
        
        return self._post_process(raw_output)
    
    def _post_process(self, raw_output: dict) -> dict:
        validated_conditions = []
        icd_codes = []
        hcc_to_icd = {}
        
        for condition in raw_output.get('conditions', []):
            icd = normalize_icd(condition['icd10_code'])
            
            # Validate: does this ICD map to a payable HCC?
            if icd in self.icd_to_hcc:
                mapped_hccs = self.icd_to_hcc[icd]
                icd_codes.append(icd)
                for hcc in mapped_hccs:
                    hcc_to_icd.setdefault(hcc, []).append(icd)
                condition['validated'] = True
                condition['mapped_hccs'] = mapped_hccs
            else:
                condition['validated'] = False
                condition['mapped_hccs'] = []
            
            validated_conditions.append(condition)
        
        # Apply hierarchy
        raw_hccs = set(hcc_to_icd.keys())
        final_hccs = apply_hierarchy(raw_hccs, self.hierarchy)
        
        # Build result
        return {
            "payable_hccs_final": sorted(final_hccs),
            "payable_hccs_raw": sorted(raw_hccs),
            "hcc_to_icd_evidence": {h: hcc_to_icd[h] for h in final_hccs if h in hcc_to_icd},
            "all_icd_codes": icd_codes,
            "hierarchy_suppressions": sorted(raw_hccs - final_hccs),
            "conditions_detail": validated_conditions,
            "negative_findings": raw_output.get('negative_findings', []),
            "model": self.model
        }
    
    def extract_batch(self, texts: list, max_workers: int = 10) -> list:
        # Concurrent extraction with rate limiting
        ...
"""
```

**Create `prompts/few_shot_examples.json`** with 3-5 realistic examples:

```json
[
  {
    "note": "DISCHARGE SUMMARY\n\nAdmission Date: 2024-01-15\nDischarge Date: 2024-01-18\n\nChief Complaint: Shortness of breath, lower extremity edema\n\nHistory of Present Illness:\n72-year-old male with known history of chronic systolic heart failure (EF 30%), type 2 diabetes mellitus with chronic kidney disease stage 4, and hypertension presented with worsening dyspnea on exertion and bilateral lower extremity edema over 3 days. Patient reports 8-pound weight gain. Currently on furosemide, lisinopril, carvedilol, metformin, insulin glargine.\n\nPhysical Examination:\nVS: BP 158/92, HR 88, RR 22, O2 sat 92% on RA\nJVP elevated to 12cm\nLungs: bilateral basilar crackles\nHeart: S3 gallop, no murmurs\nExtremities: 3+ pitting edema bilaterally\n\nLab Results:\nBNP: 1850 pg/mL\nCreatinine: 3.2 (baseline 2.8), eGFR 18\nHbA1c: 7.8%\nPotassium: 5.1\n\nAssessment and Plan:\n1. Acute on chronic systolic heart failure exacerbation - IV diuresis, I/O monitoring\n2. Type 2 diabetes with diabetic nephropathy, CKD stage 4 - continue insulin, hold metformin\n3. Hypertension - optimize medications\n\nDischarge Diagnoses:\n1. Acute on chronic systolic heart failure (EF 30%)\n2. Type 2 diabetes mellitus with diabetic chronic kidney disease\n3. CKD Stage 4\n4. Hypertension",
    "extraction": {
      "conditions": [
        {
          "description": "Chronic systolic (congestive) heart failure",
          "icd10_code": "I50.22",
          "hcc_code": "HCC224",
          "hcc_description": "Heart Failure",
          "clinical_evidence": "Known chronic systolic heart failure, EF 30%, S3 gallop, BNP 1850, bilateral edema, on carvedilol/furosemide/lisinopril",
          "confidence": "high"
        },
        {
          "description": "Type 2 diabetes mellitus with diabetic chronic kidney disease",
          "icd10_code": "E11.22",
          "hcc_code": "HCC37",
          "hcc_description": "Diabetes with Chronic Complications",
          "clinical_evidence": "Type 2 diabetes with diabetic nephropathy, CKD stage 4, HbA1c 7.8%, on insulin and metformin",
          "confidence": "high"
        },
        {
          "description": "Chronic kidney disease, stage 4",
          "icd10_code": "N18.4",
          "hcc_code": "HCC328",
          "hcc_description": "Chronic Kidney Disease, Moderate (Stage 4)",
          "clinical_evidence": "eGFR 18, Creatinine 3.2, CKD Stage 4 documented",
          "confidence": "high"
        }
      ],
      "negative_findings": [
        "No documentation of COPD or chronic respiratory disease",
        "No malignancy documented"
      ]
    }
  }
]
```

---

### STAGE 10: `run_all.py` — Orchestrator

```python
"""
run_all.py

End-to-end pipeline orchestrator.

Usage:
  python hcc_bench_v28/run_all.py                    # Run all stages
  python hcc_bench_v28/run_all.py --stage 5           # Run from stage 5 onward
  python hcc_bench_v28/run_all.py --only 5            # Run only stage 5
  python hcc_bench_v28/run_all.py --skip-transformer   # Skip transformer training (CPU mode)

Stages:
  1. acquire_reference_data     → Build V28 reference files
  2. build_payable_hcc_space    → Construct label spaces
  3. extract_mimic_hcc          → Extract MIMIC data (if enabled)
  4. generate_synthetic_data    → Generate synthetic training data via GPT-4o
  5. patient_split              → Split data by patient
  6. prepare_datasets           → Build train/val/test JSONL with labels
  7. train_tfidf_hcc            → Train TF-IDF baseline
  8. train_transformer_hcc      → Train transformer model (requires GPU)
  9. evaluate_hcc               → Evaluate all models
  10. validate_pipeline         → End-to-end validation

Each stage:
- Checks if prerequisite outputs exist
- Logs start/end time
- Saves checkpoint after completion
- Can resume from last checkpoint on failure

Implement with checkpoint tracking:
  checkpoint.json = {"last_completed_stage": 4, "timestamp": "..."}
"""
```

---

## 5. UTILITY FUNCTIONS (`utils.py`)

```python
"""
utils.py — Shared utilities

Must include:

1. ICD-10 Normalization:
   def normalize_icd(code: str) -> str:
       '''Remove dots, uppercase, strip whitespace. E11.65 → E1165'''

2. Reference Data Loaders:
   def load_icd_to_hcc_mapping(ref_dir: str) -> pd.DataFrame
   def load_hierarchy(ref_dir: str) -> dict
   def load_hcc_labels(ref_dir: str) -> dict
   def load_payable_hcc_labels(output_dir: str) -> dict
   def load_payable_icd_labels(output_dir: str) -> dict
   def load_icd_to_hcc_payable(output_dir: str) -> dict

3. Section Extraction:
   def extract_sections(text: str) -> dict:
       '''Extract Discharge Diagnoses, Assessment/Plan, Hospital Course sections'''
       Uses regex patterns for common clinical note formats.

4. Text Cleaning:
   def clean_clinical_text(text: str) -> str:
       '''Remove excessive whitespace, anonymization artifacts, etc.'''

5. Multi-hot Encoding:
   def encode_multi_hot(labels: list, label_to_idx: dict) -> list:
       '''Convert list of label strings to multi-hot vector'''

6. Config Loading:
   def load_config(config_path: str = "pipeline_config.yaml") -> dict:
       '''Load and validate pipeline config'''
"""
```

---

## 6. TESTING REQUIREMENTS

Create these test files:

### `tests/test_hierarchy.py`
```python
"""
Test hierarchy suppression logic thoroughly:
- Single HCC → no suppression
- Two HCCs in same group → keep higher
- Multiple groups → independent suppression
- HCCs from different groups → no interaction
- Empty input → empty output
- Unknown HCC codes → passed through unchanged
"""
```

### `tests/test_label_space.py`
```python
"""
Test label space construction:
- All payment HCCs present
- ICD→HCC forward mapping is correct
- No non-payment HCCs in label space
- Multi-hot encoding roundtrips correctly
"""
```

### `tests/test_predict.py`
```python
"""
Test prediction pipeline end-to-end:
- Given known clinical text, verify expected HCCs
- Verify hierarchy is applied to predictions
- Verify evidence mapping is valid
- Test OpenAI extractor with mock responses
"""
```

---

## 7. CRITICAL CONSTRAINTS — DO NOT VIOLATE

1. **Primary label space is PAYABLE HCC, not ICD-10**. ICD is only evidence/audit trail.

2. **Hierarchy suppression MUST be applied to BOTH ground truth and predictions**. Without this, evaluation is invalid.

3. **Synthetic data MUST be labeled at ICD level first, then forward-mapped to HCC**. NEVER reverse-map HCC→ICD (one-to-many = label poison).

4. **Patient-level splitting** — no data leakage across train/val/test.

5. **ICD codes must be normalized** — no dots, uppercase, stripped.

6. **Use GPT-4o** (not GPT-4o-mini) for extraction. Use GPT-4o-mini only if explicitly needed for cost savings on high-volume synthetic generation.

7. **Every payable HCC in the label space must have >= min_examples_per_label training examples**. If not, generate more synthetic data for that HCC.

8. **Fail fast** — if reference data is missing or invalid, error immediately with clear message. Don't silently produce wrong results.

9. **All files must have clear logging** — use Python logging module, INFO level by default.

10. **The `predict_openai.py` module must work standalone** — given just a medical text string and the reference files, it should extract HCCs without needing training data.

---

## 8. EXECUTION ORDER

```bash
cd ra-training-data-factory

# Install dependencies
pip install -r requirements.txt

# Stage 1: Build reference data
python -m hcc_bench_v28.acquire_reference_data

# Stage 2: Build label spaces
python -m hcc_bench_v28.build_payable_hcc_space

# Stage 3: Extract MIMIC (skip if not available)
# python -m hcc_bench_v28.extract_mimic_hcc

# Stage 4: Generate synthetic data
python -m hcc_bench_v28.generate_synthetic_data

# Stage 5: Split data
python -m hcc_bench_v28.patient_split

# Stage 6: Prepare datasets
python -m hcc_bench_v28.prepare_datasets

# Stage 7: Train models
python -m hcc_bench_v28.train_tfidf_hcc
# python -m hcc_bench_v28.train_transformer_hcc  # Requires GPU

# Stage 8: Evaluate
python -m hcc_bench_v28.evaluate_hcc

# Or run everything:
python -m hcc_bench_v28.run_all

# Production inference (standalone):
python -c "
from hcc_bench_v28.predict_openai import OpenAIHCCExtractor
extractor = OpenAIHCCExtractor()
result = extractor.extract(open('my_clinical_note.txt').read())
print(json.dumps(result, indent=2))
"
```

---

## 9. DELIVERABLES CHECKLIST

After running the full pipeline, verify these exist:

- [ ] `data/reference/v28_icd_to_hcc.csv` — ≥ 9,000 rows where is_payment_hcc=1
- [ ] `data/reference/v28_hcc_hierarchy.json` — ≥ 25 hierarchy groups
- [ ] `data/reference/v28_hcc_labels.json` — ≥ 100 payment HCC labels
- [ ] `data/hcc_bench_v28/label_spaces/payable_hcc_labels.json`
- [ ] `data/hcc_bench_v28/label_spaces/payable_icd_labels.json`
- [ ] `data/hcc_bench_v28/label_spaces/icd_to_hcc_payable.json`
- [ ] `data/hcc_bench_v28/synthetic_raw.jsonl` — ≥ 2,000 examples
- [ ] `data/hcc_bench_v28/splits/patient_split.json`
- [ ] `data/hcc_bench_v28/datasets/hcc_train.jsonl`
- [ ] `data/hcc_bench_v28/datasets/hcc_val.jsonl`
- [ ] `data/hcc_bench_v28/datasets/hcc_test.jsonl`
- [ ] `data/hcc_bench_v28/datasets/dataset_stats.json`
- [ ] `models/hcc_bench_v28/tfidf_hcc/` — all model artifacts
- [ ] `models/hcc_bench_v28/results/all_results.json`
- [ ] `models/hcc_bench_v28/results/comparison_report.html`
- [ ] `predict_openai.py` works standalone with any medical text input

---

## END OF PROMPT

Build everything. Start with Stage 1. Use clear logging. Fail fast on errors. Test as you go.
