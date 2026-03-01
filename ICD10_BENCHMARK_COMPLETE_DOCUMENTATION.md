# ICD-10 Code Prediction Benchmark — Complete Documentation

**Project:** MedInsight RA Training Data Factory
**Date:** February 2026
**Author:** Claude Code (automated pipeline) + Madhu (project owner)
**Location:** `ra-training-data-factory/icd10_bench/`

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Data Sources](#3-data-sources)
4. [Data Processing Pipeline](#4-data-processing-pipeline)
5. [Label Spaces](#5-label-spaces)
6. [Patient-Level Split](#6-patient-level-split)
7. [Dataset Statistics](#7-dataset-statistics)
8. [Models Trained](#8-models-trained)
9. [Training Infrastructure — Lambda Cloud](#9-training-infrastructure--lambda-cloud)
10. [Complete Results](#10-complete-results)
11. [Top Performing Labels](#11-top-performing-labels)
12. [Key Findings & Analysis](#12-key-findings--analysis)
13. [File Structure](#13-file-structure)
14. [How to Reproduce](#14-how-to-reproduce)
15. [How to Use the Trained Models](#15-how-to-use-the-trained-models)
16. [Prompt / Plan Used](#16-prompt--plan-used)
17. [Lambda Cloud Connection Details](#17-lambda-cloud-connection-details)
18. [Cost Summary](#18-cost-summary)
19. [Bugs Fixed During Development](#19-bugs-fixed-during-development)
20. [Next Steps & Recommendations](#20-next-steps--recommendations)

---

## 1. Project Overview

Built a **6-model ICD-10 code prediction benchmark** using MIMIC-IV clinical discharge notes. The benchmark compares TF-IDF baselines against Bio_ClinicalBERT fine-tuned models across two label granularities (full ICD-10 codes vs. 3-character categories) and two data regimes (MIMIC-only vs. MIMIC+Synthetic).

**Why:** The existing HCC classifier (115 labels) achieved 87.8% F1, but a prior attempt at ICD-10 code prediction (3,191 labels) on synthetic-only data failed at 0.7% F1 due to extreme label sparsity. This benchmark uses real MIMIC-IV clinical data to establish proper baselines and prove the approach works.

---

## 2. Problem Statement

- **Task:** Multi-label classification — given a clinical discharge note, predict all applicable ICD-10 diagnosis codes
- **Challenge:** ICD-10 has thousands of codes; most are rare in any dataset (long-tail distribution)
- **Approach:** Reduce to top-500 codes + 3-char category rollup; use real clinical data (MIMIC-IV) instead of only synthetic
- **Comparison:** TF-IDF baselines vs. BERT fine-tuning, MIMIC-only vs. MIMIC+Synthetic ablation

---

## 3. Data Sources

### MIMIC-IV (Primary)
- **Source:** PhysioNet MIMIC-IV v2.2 (de-identified clinical data from Beth Israel Deaconess Medical Center)
- **Files Used:**
  - `diagnoses_icd.csv.gz` — ICD-10 diagnosis codes per hospital admission
  - `discharge.csv.gz` — Discharge summary notes (free text)
  - `d_icd_diagnoses.csv.gz` — ICD-10 code descriptions/labels
- **Location:** `C:/Users/madhu/Downloads/` (downloaded from PhysioNet)
- **Size:** ~1.2 GB compressed

### Synthetic Data (Supplementary)
- **Source:** GPT-4 generated clinical notes with HCC labels (from earlier project phase)
- **File:** `data/output/train.jsonl`
- **Purpose:** Added to MIMIC training data for the "+Synthetic" ablation variants
- **Conversion:** HCC labels reverse-mapped to ICD-10 codes via `data/reference/v28_icd_to_hcc.csv`

### Reference Data
- **ICD-10 to HCC Mapping:** `data/reference/v28_icd_to_hcc.csv`
  - 7,903 ICD-10 code entries
  - Maps each code to CMS-HCC V28 categories
  - Format: `icd10_code, cc_number, hcc_code, cc_label, is_payment_hcc`

---

## 4. Data Processing Pipeline

### Step 1: Extract MIMIC Data (`extract_mimic_icd10.py`)

**What it does:**
1. Reads MIMIC-IV CSV.GZ files (handles gzip transparently)
2. Joins discharge notes with ICD-10 diagnoses by `hadm_id` (hospital admission ID)
3. Preserves `subject_id` for patient-level splitting (prevents data leakage)
4. Filters to ICD-10 codes only (excludes ICD-9)
5. Keeps the longest note per admission
6. Extracts clinical sections: Assessment/Plan, Discharge Diagnoses, HPI, Hospital Course
7. Maps ICD-10 codes to HCC categories
8. Filters out notes shorter than 200 characters

**Output:** `data/icd10_bench/mimic_icd10_raw.jsonl`

**Extraction Results:**
- 121,535 total examples (discharge note + ICD-10 codes)
- 65,665 unique patients (`subject_id`)
- 16,135 unique ICD-10 codes across all admissions
- 2,557 codes appearing 50+ times

**Sample record structure:**
```json
{
  "id": "mimic_10000032_29079034",
  "subject_id": 10000032,
  "hadm_id": 29079034,
  "text": "Name: ___  Unit No: ___  Admission Date...",
  "icd10_codes": ["E11.9", "I10", "E78.5", "Z79.4"],
  "hcc_codes": ["HCC 37", "HCC 226"],
  "source": "mimic",
  "code_descriptions": {"E11.9": "Type 2 diabetes mellitus without complications", ...}
}
```

### Step 2: Build Label Spaces (`build_label_spaces.py`)

**What it does:**
1. Counts frequency of every ICD-10 code across all 121,535 examples
2. Selects top 500 most frequent codes for "fullcode" label space
3. Derives 3-character categories (e.g., E11.9 -> E11) and keeps those with freq >= 5 for "category" label space
4. Maps each code/category to its HCC grouping
5. Creates `code_to_idx` and `cat_to_idx` mappings for model training

**Output:**
- `data/icd10_bench/label_spaces/fullcode_labels.json` — 500 labels
- `data/icd10_bench/label_spaces/category_labels.json` — 1,415 labels
- `data/icd10_bench/code_frequencies.json` — All code frequencies

### Step 3: Patient-Level Split (`patient_split.py`)

**What it does:**
1. Collects all unique `subject_id` values (65,665 patients)
2. Determines most common HCC per patient for stratification
3. Splits patients 70/15/15 into train/val/test (stratified by HCC)
4. Verifies zero patient overlap between splits
5. All admissions for a given patient go to the same split

**Output:** `data/icd10_bench/splits/patient_split.json`

**Split Results:**
| Split | Patients | Admissions |
|-------|----------|------------|
| Train | 45,743 | 85,367 |
| Val | 9,758 | 17,814 |
| Test | 9,919 | 18,354 |
| **Total** | **65,420** | **121,535** |

**Zero patient leakage verified** — no `subject_id` appears in more than one split.

### Step 4: Prepare Datasets (`prepare_datasets.py`)

**What it does:**
1. Applies patient split to raw data — assigns each record to train/val/test
2. Filters codes to the selected label spaces (top-500 fullcode, category)
3. Creates multi-hot label vectors
4. For MIMIC+Synthetic variants: converts synthetic HCC data to ICD-10 codes via reverse mapping and appends to training set only
5. Generates 8 dataset files

**Output:** `data/icd10_bench/datasets/`
- `mimic_fullcode_train.jsonl` (85,367 examples)
- `mimic_fullcode_val.jsonl` (17,814 examples)
- `mimic_fullcode_test.jsonl` (18,354 examples)
- `mimic_category_train.jsonl` (85,367 examples)
- `mimic_category_val.jsonl` (17,814 examples)
- `mimic_category_test.jsonl` (18,354 examples)
- `mimic_synth_fullcode_train.jsonl` (85,367 + synthetic)
- `mimic_synth_category_train.jsonl` (85,367 + synthetic)

---

## 5. Label Spaces

### Full-Code (500 labels)
- Top 500 ICD-10 codes by frequency
- Examples: `E11.9` (Type 2 diabetes), `I10` (Hypertension), `I50.22` (Heart failure), `N18.6` (End-stage renal disease)
- Covers the most clinically relevant and frequent diagnoses

### Category (1,415 labels)
- 3-character ICD-10 category prefixes (e.g., `E11`, `I50`, `N18`)
- All categories with frequency >= 5 in the dataset
- Originally estimated ~150 labels, but actual data yielded 1,415 (no RA-specific filtering was applied)
- Higher granularity than expected — this explains lower category model performance

---

## 6. Patient-Level Split

**Why patient-level?** Clinical ML best practice. If the same patient's different admissions appear in both train and test, the model may learn patient-specific patterns (age, comorbidities, writing style of their usual physician) rather than generalizable diagnosis prediction. Patient-level split ensures the model is tested on truly unseen patients.

**Stratification:** Split was stratified by each patient's most common HCC category (109 strata), ensuring similar disease distributions across train/val/test.

---

## 7. Dataset Statistics

| Metric | Value |
|--------|-------|
| Total examples | 121,535 |
| Unique patients | 65,665 |
| Unique ICD-10 codes (all) | 16,135 |
| Codes with 50+ examples | 2,557 |
| Full-code labels | 500 |
| Category labels | 1,415 |
| Train examples | 85,367 |
| Val examples | 17,814 |
| Test examples | 18,354 |
| Avg codes per admission | ~8-12 |
| Min text length | 200 chars |

---

## 8. Models Trained

### 8.1 TF-IDF Baselines (2 models)

**Architecture:**
- TfidfVectorizer (50,000 features, unigram+bigram, sublinear_tf=True, min_df=3)
- OneVsRestClassifier(LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000))
- Per-label threshold optimization on validation set (precision-recall curve)

**Variants:**
1. **TF-IDF Full-code** — 500 ICD-10 labels, MIMIC data
2. **TF-IDF Category** — 1,415 category labels, MIMIC data

**Training:** Run locally on CPU. ~6 min (fullcode) + ~13 min (category).

### 8.2 BERT Models (4 models)

**Architecture:**
- Base: `emilyalsentzer/Bio_ClinicalBERT` (BERT pre-trained on MIMIC-III clinical notes)
- Classification head: [CLS] -> Dropout(0.1) -> Linear(768, num_labels)
- Loss: BCEWithLogitsLoss with class weights (pos_weight_cap=10.0)
- Reuses `HCCClassifierWithWeights` from existing `training/model.py`

**Hyperparameters:**
| Parameter | Value |
|-----------|-------|
| max_length | 512 tokens |
| epochs | 5 |
| batch_size | 16 |
| gradient_accumulation | 2 (effective batch = 32) |
| learning_rate | 2e-5 |
| weight_decay | 0.01 |
| warmup_ratio | 0.1 |
| max_grad_norm | 1.0 |
| FP16 | True |
| early_stopping_patience | 2 |
| optimizer | AdamW |

**Variants:**
1. **BERT Full-code MIMIC** — 500 labels, MIMIC-only training data
2. **BERT Full-code MIMIC+Synth** — 500 labels, MIMIC + synthetic training data
3. **BERT Category MIMIC** — 1,415 labels, MIMIC-only training data
4. **BERT Category MIMIC+Synth** — 1,415 labels, MIMIC + synthetic training data

**Training:** Run on Lambda Cloud A100 40GB GPU. ~29-39 min per model.

---

## 9. Training Infrastructure — Lambda Cloud

### Why Lambda Cloud?
- Azure ML had no GPU quota available for the subscription
- Lambda Cloud offers on-demand A100 GPUs at $1.29/hr with no commitment or long-term contract
- Simple REST API for instance management

### Instance Details
- **GPU:** NVIDIA A100 40GB SXM4 (1x)
- **Instance type:** `gpu_1x_a100_sxm4`
- **Region:** `us-east-1`
- **Cost:** $1.29/hour
- **OS:** Ubuntu with PyTorch pre-installed
- **Instance ID:** `569a0af468774f7bac431007c44b7a45`
- **IP:** `150.136.64.225` (now terminated)

### Connection Method
1. Generated ED25519 SSH key pair locally (`~/.ssh/lambda_key`)
2. Registered public key with Lambda Cloud API
3. Launched instance via REST API
4. Connected via SSH: `ssh -i ~/.ssh/lambda_key ubuntu@150.136.64.225`

### Data Transfer
- Uploaded project code + prepared datasets via `scp` from local machine
- Total upload: ~1.5 GB (datasets + code)

### Training Execution
- Used `tmux` for persistent sessions (survives SSH disconnects)
- Ran all 4 BERT variants sequentially via `train_bert_icd10.py --variant all`
- Monitored progress via `tail -f` on training logs

### Dependency Fixes Required on Lambda
1. `pip install --upgrade filelock` — old version broke huggingface_hub
2. `pip install --upgrade Pillow` — old PIL missing `Resampling` attribute, broke transformers import
3. `pip install pyyaml scikit-learn` — not pre-installed

### Results Download
- Downloaded trained model results via `scp` back to local machine
- Instance terminated immediately after to minimize cost

---

## 10. Complete Results

### Summary Table — Test Set Metrics

| Model | F1 Micro | F1 Macro | Precision Micro | Recall Micro | P@5 | R@5 | P@8 | R@8 | P@15 | R@15 |
|-------|----------|----------|-----------------|--------------|-----|-----|-----|-----|------|------|
| **TF-IDF Full-code (500)** | **0.4034** | **0.3266** | 0.3518 | 0.4727 | 0.4692 | 0.2705 | 0.4068 | 0.3613 | 0.3131 | 0.4978 |
| TF-IDF Category (1415) | 0.1835 | 0.2030 | 0.1112 | 0.5235 | **0.6239** | 0.2854 | **0.5420** | **0.3809** | **0.4177** | **0.5243** |
| BERT Full-code MIMIC (500) | 0.3276 | 0.2481 | 0.2557 | 0.4559 | 0.4351 | 0.2491 | 0.3769 | 0.3333 | 0.2920 | 0.4639 |
| **BERT Full-code MIMIC+Synth (500)** | 0.3356 | 0.2533 | 0.2642 | 0.4602 | 0.4496 | 0.2586 | 0.3875 | 0.3436 | 0.2989 | 0.4756 |
| BERT Category MIMIC (1415) | 0.1490 | 0.1314 | 0.0875 | 0.5013 | 0.5591 | 0.2523 | 0.4846 | 0.3372 | 0.3788 | 0.4723 |
| **BERT Category MIMIC+Synth (1415)** | 0.1624 | 0.1340 | 0.0969 | 0.5005 | 0.5751 | 0.2595 | 0.4997 | 0.3471 | 0.3887 | 0.4844 |

### Training Time per Model

| Model | Training Time | Best Epoch | Where |
|-------|--------------|------------|-------|
| TF-IDF Full-code | 357 sec (~6 min) | — | Local CPU |
| TF-IDF Category | 809 sec (~13 min) | — | Local CPU |
| BERT Full-code MIMIC | 1,757 sec (~29 min) | Epoch 4/5 | Lambda A100 |
| BERT Full-code MIMIC+Synth | 2,072 sec (~35 min) | Epoch 5/5 | Lambda A100 |
| BERT Category MIMIC | 1,842 sec (~31 min) | Epoch 5/5 | Lambda A100 |
| BERT Category MIMIC+Synth | 2,350 sec (~39 min) | Epoch 4/5 | Lambda A100 |

### BERT Training History (Full-code MIMIC — best overall BERT)

| Epoch | Train Loss | Val F1 Micro | Val F1 Macro |
|-------|-----------|--------------|--------------|
| 1 | 0.4511 | 0.2979 | 0.1081 |
| 2 | 0.3408 | 0.3337 | 0.1737 |
| 3 | 0.3170 | 0.3397 | 0.2014 |
| 4 | 0.3005 | 0.3428 | 0.2210 |
| 5 | 0.2871 | 0.3408 | 0.2346 |

---

## 11. Top Performing Labels

### TF-IDF Full-code — Top 20 by F1

| ICD-10 Code | Description | F1 | Precision | Recall | Support |
|-------------|-------------|-----|-----------|--------|---------|
| N18.6 | End-stage renal disease | 0.852 | 0.838 | 0.868 | 742 |
| Z99.2 | Dependence on renal dialysis | 0.837 | 0.809 | 0.867 | 622 |
| C90.00 | Multiple myeloma | 0.822 | 0.785 | 0.863 | 131 |
| Z51.11 | Encounter for chemotherapy | 0.799 | 0.806 | 0.793 | 357 |
| Z95.1 | Presence of coronary bypass graft | 0.749 | 0.779 | 0.721 | 863 |
| I67.1 | Cerebral aneurysm | 0.724 | 0.902 | 0.605 | 152 |
| I25.10 | Atherosclerotic heart disease | 0.702 | 0.695 | 0.710 | 3,284 |
| I10 | Essential hypertension | 0.698 | 0.653 | 0.750 | 6,573 |
| E78.5 | Hyperlipidemia | 0.691 | 0.640 | 0.751 | 6,564 |
| C22.0 | Liver cell carcinoma | 0.688 | 0.603 | 0.802 | 121 |
| Z51.5 | Encounter for palliative care | 0.674 | 0.647 | 0.703 | 681 |
| J44.1 | COPD with acute exacerbation | 0.668 | 0.698 | 0.640 | 292 |
| G35 | Multiple sclerosis | 0.667 | 0.914 | 0.525 | 101 |
| C79.31 | Secondary malignant neoplasm of brain | 0.665 | 0.699 | 0.634 | 205 |
| Z94.4 | Liver transplant status | 0.665 | 0.577 | 0.784 | 134 |
| Z21 | Asymptomatic HIV infection status | 0.664 | 0.591 | 0.758 | 219 |
| J39.8 | Other diseases of upper respiratory tract | 0.663 | 0.700 | 0.630 | 100 |
| J45.901 | Unspecified asthma, mild | 0.655 | 0.631 | 0.681 | 113 |
| R45.851 | Suicidal ideations | 0.647 | 0.588 | 0.719 | 274 |
| M35.3 | Polymyalgia rheumatica | 0.644 | 0.835 | 0.524 | 126 |

### TF-IDF Category — Top 10 by F1

| Category | F1 | Precision | Recall | Support |
|----------|-----|-----------|--------|---------|
| C90 (Multiple myeloma) | 0.891 | 0.912 | 0.871 | 155 |
| K35 (Acute appendicitis) | 0.885 | 0.915 | 0.857 | 126 |
| Z3A (Weeks of gestation) | 0.882 | 0.835 | 0.935 | 260 |
| Z37 (Outcome of delivery) | 0.880 | 0.892 | 0.868 | 114 |
| G80 (Cerebral palsy) | 0.857 | 0.931 | 0.794 | 68 |
| I48 (Atrial fibrillation) | 0.845 | 0.901 | 0.796 | 3,310 |
| G70 (Myasthenia gravis) | 0.844 | 0.902 | 0.793 | 58 |
| S72 (Fracture of femur) | 0.837 | 0.794 | 0.885 | 218 |
| S82 (Fracture of lower leg) | 0.817 | 0.834 | 0.800 | 220 |
| C92 (Myeloid leukemia) | 0.816 | 0.805 | 0.828 | 169 |

---

## 12. Key Findings & Analysis

### Finding 1: TF-IDF Outperforms BERT on Full-code Prediction

**TF-IDF Full-code F1: 0.4034 vs. BERT Full-code F1: 0.3276 (+23% advantage for TF-IDF)**

**Why:** BERT's 512-token limit truncates long discharge notes (often 2,000+ tokens), losing critical information from later sections. TF-IDF processes the entire document. This is a well-known limitation — "Longformer" or "BigBird" architectures handle this better.

### Finding 2: Category Models Underperform Due to Label Count

The category space (1,415 labels) is much larger than the full-code space (500 labels), which is counterintuitive. This happened because ALL 3-char categories with freq >= 5 were included, not just RA-relevant ones. With 1,415 labels, many are extremely rare, dragging down macro-averaged metrics.

**P@5 tells a different story:** Category TF-IDF achieves P@5 = 0.624 vs Full-code TF-IDF P@5 = 0.469 — the top-5 predicted categories are more accurate than the top-5 predicted full codes.

### Finding 3: Synthetic Data Provides Modest Improvement

| Comparison | MIMIC-only | MIMIC+Synth | Delta |
|-----------|-----------|-------------|-------|
| BERT Full-code F1 | 0.3276 | 0.3356 | +0.008 (+2.4%) |
| BERT Category F1 | 0.1490 | 0.1624 | +0.013 (+9.0%) |

Synthetic data helps marginally, especially for the category model where it adds diversity to rare categories. The improvement is modest because synthetic data was originally generated for HCC classification (115 labels), not ICD-10 codes (thousands of labels).

### Finding 4: Strong Performance on Specific Conditions

Several clinically important conditions achieve excellent per-label performance:
- **End-stage renal disease (N18.6):** F1 = 0.852 — highly distinctive clinical presentations
- **Dialysis status (Z99.2):** F1 = 0.837 — always explicitly documented
- **Multiple myeloma (C90.00):** F1 = 0.822 — distinctive oncology notes
- **Chemotherapy encounter (Z51.11):** F1 = 0.799 — clear procedural context

### Finding 5: 40% F1 on 500 Labels is a Strong Baseline

For context, the prior synthetic-only attempt achieved 0.7% F1 on 3,191 labels. Achieving 40% F1 on 500 labels from MIMIC data is a ~57x improvement and a viable starting point for a production system.

---

## 13. File Structure

```
ra-training-data-factory/
├── icd10_bench/                        # Main benchmark package
│   ├── __init__.py                     # Package init
│   ├── config.yaml                     # All hyperparameters and paths
│   ├── utils.py                        # ICD-10 normalization, I/O helpers
│   ├── extract_mimic_icd10.py          # Step 1: MIMIC data extraction
│   ├── build_label_spaces.py           # Step 2: Label space construction
│   ├── patient_split.py                # Step 3: Patient-level split
│   ├── prepare_datasets.py             # Step 4: Dataset assembly
│   ├── dataset_icd10_bench.py          # PyTorch Dataset class
│   ├── metrics_icd10_bench.py          # F1, P@k, R@k, per-HCC recall
│   ├── train_tfidf_baseline.py         # Step 5a: TF-IDF training
│   ├── train_bert_icd10.py             # Step 5b: BERT fine-tuning
│   ├── evaluate_icd10.py               # Step 6: Evaluation & HTML report
│   ├── run_all.py                      # Master orchestration script
│   ├── azure_setup.py                  # Azure ML provisioning (unused)
│   └── azure_submit.py                 # Azure ML job submission (unused)
│
├── data/icd10_bench/                   # Generated data
│   ├── mimic_icd10_raw.jsonl           # 121,535 raw extracted records
│   ├── code_frequencies.json           # All ICD-10 code frequencies
│   ├── label_spaces/
│   │   ├── fullcode_labels.json        # 500-label code_to_idx mapping
│   │   └── category_labels.json        # 1,415-label cat_to_idx mapping
│   ├── splits/
│   │   └── patient_split.json          # Train/val/test patient assignment
│   └── datasets/
│       ├── mimic_fullcode_train.jsonl   # 85,367 training examples
│       ├── mimic_fullcode_val.jsonl     # 17,814 validation examples
│       ├── mimic_fullcode_test.jsonl    # 18,354 test examples
│       ├── mimic_category_train.jsonl
│       ├── mimic_category_val.jsonl
│       ├── mimic_category_test.jsonl
│       ├── mimic_synth_fullcode_train.jsonl  # MIMIC + synthetic
│       ├── mimic_synth_category_train.jsonl  # MIMIC + synthetic
│       └── dataset_stats.json
│
├── models/icd10_bench/                 # Trained model artifacts
│   ├── tfidf_fullcode/
│   │   ├── vectorizer.pkl              # TF-IDF vectorizer
│   │   ├── classifier.pkl              # LogisticRegression classifier
│   │   ├── mlb.pkl                     # MultiLabelBinarizer
│   │   ├── optimal_thresholds.npy      # Per-label thresholds
│   │   └── results.json                # Full metrics
│   ├── tfidf_category/
│   │   └── (same structure)
│   ├── bert_fullcode_mimic/
│   │   ├── label_to_idx.json           # Label mapping
│   │   ├── optimal_thresholds.npy      # Per-label thresholds
│   │   └── results.json                # Full metrics + training history
│   ├── bert_fullcode_synth/
│   │   └── (same structure)
│   ├── bert_category_mimic/
│   │   └── (same structure)
│   ├── bert_category_synth/
│   │   └── (same structure)
│   └── results/
│       ├── all_results.json            # Combined results for all 6 models
│       ├── bert_all_results.json       # BERT-only results
│       └── comparison_report.html      # Visual HTML report
│
├── training/                           # Existing HCC classifier (reused)
│   ├── model.py                        # HCCClassifierWithWeights (reused by BERT)
│   ├── metrics.py                      # Metrics helpers (patterns reused)
│   ├── dataset.py                      # HCCDataset (pattern reused)
│   ├── train.py                        # Training loop (pattern reused)
│   └── evaluate.py                     # Evaluation (pattern reused)
│
└── data/reference/
    └── v28_icd_to_hcc.csv             # ICD-10 -> HCC mapping (7,903 codes)
```

---

## 14. How to Reproduce

### Prerequisites
```bash
pip install torch transformers scikit-learn numpy pyyaml
```

### Option A: Run Everything End-to-End
```bash
cd ra-training-data-factory

# Run all steps (requires MIMIC-IV files in configured location)
python icd10_bench/run_all.py --local

# Or run specific steps
python icd10_bench/run_all.py --local --step 1      # Extract MIMIC
python icd10_bench/run_all.py --local --step 2      # Build label spaces
python icd10_bench/run_all.py --local --step 3      # Patient split
python icd10_bench/run_all.py --local --step 4      # Prepare datasets
python icd10_bench/run_all.py --local --step 5a     # Train TF-IDF
python icd10_bench/run_all.py --local --step 5b     # Train BERT (needs GPU)
python icd10_bench/run_all.py --local --step 6      # Evaluate all
```

### Option B: Run Individual Scripts
```bash
cd ra-training-data-factory

# Step 1: Extract MIMIC data
python icd10_bench/extract_mimic_icd10.py

# Step 2: Build label spaces
python icd10_bench/build_label_spaces.py

# Step 3: Patient-level split
python icd10_bench/patient_split.py

# Step 4: Prepare datasets
python icd10_bench/prepare_datasets.py

# Step 5a: Train TF-IDF baselines (CPU, ~20 min)
python icd10_bench/train_tfidf_baseline.py

# Step 5b: Train BERT models (GPU recommended, ~2.5 hrs on A100)
python icd10_bench/train_bert_icd10.py --variant all
# Or specific variants:
python icd10_bench/train_bert_icd10.py --variant bert_fullcode_mimic

# Step 6: Evaluate and generate report
python icd10_bench/evaluate_icd10.py
```

### Option C: Train on Lambda Cloud GPU

```bash
# 1. Launch instance via API
curl -u <API_KEY>: https://cloud.lambdalabs.com/api/v1/instance-operations/launch \
  -d '{"region_name":"us-east-1","instance_type_name":"gpu_1x_a100_sxm4","ssh_key_names":["your-key"]}'

# 2. Upload data
scp -i ~/.ssh/lambda_key -r data/icd10_bench/ ubuntu@<IP>:~/data/icd10_bench/
scp -i ~/.ssh/lambda_key -r icd10_bench/ ubuntu@<IP>:~/icd10_bench/
scp -i ~/.ssh/lambda_key -r training/ ubuntu@<IP>:~/training/

# 3. SSH in and install deps
ssh -i ~/.ssh/lambda_key ubuntu@<IP>
pip install pyyaml scikit-learn --upgrade filelock Pillow

# 4. Run training in tmux
tmux new -s train
python icd10_bench/train_bert_icd10.py --variant all

# 5. Download results
scp -i ~/.ssh/lambda_key -r ubuntu@<IP>:~/models/icd10_bench/ models/icd10_bench/

# 6. Terminate instance to stop billing
curl -u <API_KEY>: https://cloud.lambdalabs.com/api/v1/instance-operations/terminate \
  -d '{"instance_ids":["<INSTANCE_ID>"]}'
```

### Configuration
All hyperparameters are in `icd10_bench/config.yaml`. Key settings to adjust:
- `paths.mimic_dir` — Location of MIMIC-IV CSV files
- `label_spaces.top_k_codes` — Number of full-code labels (default 500)
- `training.num_epochs` — BERT training epochs (default 5)
- `training.batch_size` — Batch size (default 16, adjust for GPU VRAM)

---

## 15. How to Use the Trained Models

### TF-IDF Inference
```python
import pickle
import numpy as np
from pathlib import Path

# Load model artifacts
model_dir = Path("models/icd10_bench/tfidf_fullcode")
vectorizer = pickle.load(open(model_dir / "vectorizer.pkl", "rb"))
classifier = pickle.load(open(model_dir / "classifier.pkl", "rb"))
mlb = pickle.load(open(model_dir / "mlb.pkl", "rb"))
thresholds = np.load(model_dir / "optimal_thresholds.npy")

# Predict
text = "Patient admitted with acute exacerbation of COPD..."
X = vectorizer.transform([text])
probs = classifier.predict_proba(X).toarray()[0]  # or .todense()

# Apply per-label thresholds
predictions = (probs >= thresholds).astype(int)
predicted_codes = mlb.inverse_transform(predictions.reshape(1, -1))[0]
print("Predicted ICD-10 codes:", predicted_codes)
```

### BERT Inference
```python
import torch
import json
from transformers import AutoTokenizer
from training.model import HCCClassifierWithWeights  # reused architecture

# Load
model_dir = Path("models/icd10_bench/bert_fullcode_mimic")
label_to_idx = json.load(open(model_dir / "label_to_idx.json"))
thresholds = np.load(model_dir / "optimal_thresholds.npy")
idx_to_label = {v: k for k, v in label_to_idx.items()}

tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
model = HCCClassifierWithWeights.from_pretrained(
    model_dir, num_labels=len(label_to_idx)
)
model.eval()

# Predict
text = "Patient admitted with acute exacerbation of COPD..."
inputs = tokenizer(text, max_length=512, truncation=True, padding="max_length",
                   return_tensors="pt")
with torch.no_grad():
    logits = model(**inputs).logits
probs = torch.sigmoid(logits).squeeze().numpy()

# Apply thresholds
predicted_indices = np.where(probs >= thresholds)[0]
predicted_codes = [idx_to_label[i] for i in predicted_indices]
print("Predicted ICD-10 codes:", predicted_codes)
```

---

## 16. Prompt / Plan Used

### Initial Prompt Given to Claude Code

The project was initiated with a detailed implementation plan specifying:

1. **6 models to build:** 2 TF-IDF baselines + 4 BERT variants
2. **2 label spaces:** Full-code (top-500) + Category (3-char, estimated ~150)
3. **2 data modes:** MIMIC-only vs MIMIC+Synthetic
4. **Patient-level split:** 70/15/15 stratified by HCC
5. **Evaluation metrics:** Micro/Macro F1, P@k, R@k, per-label F1, per-HCC recall
6. **Infrastructure:** Originally Azure ML, pivoted to Lambda Cloud

### Phase-by-Phase Execution

**Phase A (Infrastructure):** Azure setup attempted but blocked by GPU quota. Pivoted to Lambda Cloud.

**Phase B (Data Prep — Local CPU):**
- Ran Steps 1-4 locally: extraction, label spaces, patient split, dataset preparation
- Total time: ~30 minutes

**Phase C (Model Training):**
- TF-IDF baselines: Trained locally on CPU (~20 min total)
- BERT models: Trained on Lambda Cloud A100 GPU (~2.5 hrs total for all 4 variants)

**Phase D (Evaluation):**
- Ran evaluation locally after downloading BERT results from Lambda
- Generated HTML comparison report and JSON results

### Key Decisions Made During Execution

1. **Dropped Azure, used Lambda Cloud** — Azure had no GPU quota; Lambda offered on-demand A100 at $1.29/hr
2. **Ran data prep locally** — Only GPU training needed cloud; data prep ran fine on CPU
3. **All 4 BERT variants sequential** — Ran one after another on single A100 to avoid OOM
4. **Per-label threshold optimization** — Optimized decision thresholds per label on validation set using precision-recall curves

---

## 17. Lambda Cloud Connection Details

### API Access
- **API Endpoint:** `https://cloud.lambdalabs.com/api/v1/`
- **Authentication:** Bearer token (API key)
- **API Key:** `secret_icdml_bccc792e6dcb41f3b05e8052308bd72b.zaVmgHV62zo90prQvR36ihUEpk0uqmUl`

### SSH Access
- **Key type:** ED25519
- **Private key:** `~/.ssh/lambda_key`
- **Public key:** `~/.ssh/lambda_key.pub`
- **Key name in Lambda:** `lambda-cloud`
- **SSH command:** `ssh -i ~/.ssh/lambda_key ubuntu@<INSTANCE_IP>`

### API Commands Used

```bash
# List available instance types
curl -s -u $API_KEY: https://cloud.lambdalabs.com/api/v1/instance-types

# Launch instance
curl -s -u $API_KEY: https://cloud.lambdalabs.com/api/v1/instance-operations/launch \
  -d '{"region_name":"us-east-1","instance_type_name":"gpu_1x_a100_sxm4","ssh_key_names":["lambda-cloud"],"name":"icd10-bench"}'

# Check instance status
curl -s -u $API_KEY: https://cloud.lambdalabs.com/api/v1/instances

# Terminate instance (IMPORTANT: stops billing!)
curl -s -u $API_KEY: https://cloud.lambdalabs.com/api/v1/instance-operations/terminate \
  -d '{"instance_ids":["<INSTANCE_ID>"]}'
```

### Instance Used
- **Instance ID:** `569a0af468774f7bac431007c44b7a45`
- **IP Address:** `150.136.64.225`
- **Status:** TERMINATED (no longer billable)
- **Runtime:** ~2.5 hours
- **Cost:** ~$3.30

---

## 18. Cost Summary

| Item | Cost |
|------|------|
| Lambda Cloud A100 (~2.5 hrs at $1.29/hr) | ~$3.30 |
| MIMIC-IV data access (PhysioNet) | Free (credentialed) |
| Synthetic data generation (prior phase) | Already done |
| Local compute (TF-IDF + data prep) | $0 (laptop) |
| **Total** | **~$3.30** |

Original Azure estimate was $32-110 for 24-36 hours. Lambda Cloud saved significant cost due to faster A100 training (~2.5 hrs vs estimated 24-36 hrs).

---

## 19. Bugs Fixed During Development

### Bug 1: Double Extension in File Search
- **Problem:** `find_mimic_file()` received `base_name="diagnoses_icd.csv"` from config, then appended `.csv.gz`, creating `diagnoses_icd.csv.csv.gz`
- **Fix:** Strip extensions before searching: `stem = base_name.replace(".csv.gz", "").replace(".csv", "")`
- **File:** `icd10_bench/utils.py:89`

### Bug 2: Lambda SSH Key Count
- **Problem:** Lambda API rejected launch request with "Invalid number of SSH keys. Specify exactly one SSH key name." when two keys were provided
- **Fix:** Sent only `["lambda-cloud"]` instead of two key names

### Bug 3: Filelock Version Conflict
- **Problem:** Lambda's pre-installed `filelock` was too old for `huggingface_hub`, causing `TypeError: BaseFileLock.__init__() got an unexpected keyword argument 'mode'`
- **Fix:** `pip install --upgrade filelock` (upgraded to 3.24.3)

### Bug 4: Pillow Version Conflict
- **Problem:** Lambda's pre-installed Pillow was too old, missing `PIL.Image.Resampling` attribute, causing `transformers` 5.2.0 BertModel import to fail
- **Fix:** `pip install --upgrade Pillow` (upgraded to 12.1.1)

---

## 20. Next Steps & Recommendations

### Immediate Improvements
1. **Reduce category labels to ~150-200** — Filter to RA-relevant categories only or increase min_frequency to reduce from 1,415 to ~150
2. **Use Longformer/BigBird** — Handle full discharge notes (2000+ tokens) instead of truncating at 512
3. **Label-aware attention** — Use LAAT or label attention mechanisms for multi-label classification
4. **Ensemble TF-IDF + BERT** — Combine TF-IDF's full-text advantage with BERT's contextual understanding

### Production Path
1. **Deploy TF-IDF Full-code** as the immediate production baseline (40.3% F1, fast inference)
2. **Fine-tune on domain data** — Continue training on institution-specific notes
3. **Hierarchical prediction** — Predict category first, then full code within category
4. **Active learning** — Use model uncertainty to prioritize human review of ambiguous cases

### Data Improvements
1. **More synthetic data with ICD-10 labels** — Generate synthetic notes targeting specific ICD-10 codes (not just HCC)
2. **Note section weighting** — Give higher weight to Discharge Diagnoses section
3. **Multi-note per patient** — Use history of prior notes as additional context

---

## Appendix: Existing Codebase Integration

This benchmark reuses several components from the existing HCC classifier:

| Component | Source | How Reused |
|-----------|--------|------------|
| `HCCClassifierWithWeights` | `training/model.py` | BERT model architecture (BERT + classification head) |
| `compute_pos_weights()` | `training/model.py` | Class-weighted loss computation |
| Training loop pattern | `training/train.py` | Epoch training, evaluation, early stopping |
| `HCCDataset` pattern | `training/dataset.py` | JSONL loading, tokenization, multi-hot encoding |
| HTML report pattern | `training/evaluate.py` | Comparison report generation |
| ICD-10 -> HCC mapping | `data/reference/v28_icd_to_hcc.csv` | Code-to-HCC assignment |

The ICD-10 benchmark validates whether the existing model architecture (Bio_ClinicalBERT + linear head) can scale from 115 HCC labels to 500+ ICD-10 codes, and establishes TF-IDF baselines that any BERT model should eventually beat.

---

*Generated by Claude Code as part of the MedInsight RA Training Data Factory project.*
