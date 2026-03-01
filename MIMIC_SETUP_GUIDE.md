# MIMIC-IV Data Setup Guide

## Why MIMIC Data Matters
- Real clinical notes from Beth Israel Deaconess Medical Center
- ~330,000 hospital admissions with discharge summaries
- Real ICD-10 diagnoses coded by professional coders
- Dramatically improves model accuracy vs synthetic-only training

## Step 1: Get PhysioNet Access (1-2 weeks)
1. Create account at https://physionet.org/register/
2. Complete CITI "Data or Specimens Only Research" training
3. Submit credentialing application
4. Wait for approval (usually 3-7 business days)

## Step 2: Access MIMIC-IV
1. Go to https://physionet.org/content/mimiciv/2.2/
2. Sign the data use agreement
3. Download these files:
   - hosp/discharge.csv.gz (~600MB)
   - hosp/diagnoses_icd.csv.gz (~30MB)
   - hosp/d_icd_diagnoses.csv.gz (~1MB)

## Step 3: Place Files
Place in: ra-training-data-factory/data/mimic/
- discharge.csv.gz
- diagnoses_icd.csv.gz
- d_icd_diagnoses.csv.gz

## Step 4: Enable MIMIC Processing
Edit pipeline_config.yaml:
```yaml
mimic:
  enabled: true
```

## Step 5: Run
```bash
python -m hcc_bench_v28.extract_mimic_hcc
```

Expected output: ~40,000-50,000 records in data/hcc_bench_v28/mimic_raw.jsonl
