# Getting Real Clinical Data from MIMIC — Step by Step

## What is MIMIC?

MIMIC (Medical Information Mart for Intensive Care) is the world's largest **free, publicly available** database of real de-identified clinical records. It contains:
- **MIMIC-III**: 40,000+ ICU patients (2001-2012), Beth Israel Deaconess Medical Center
- **MIMIC-IV**: 300,000+ hospital admissions (2008-2019), same hospital

These are REAL doctor's notes, lab results, diagnoses, procedures — exactly what our model needs to learn from.

## Why Do We Need It?

Our current training data is 100% synthetic (AI-written). Think of it like studying from practice tests vs. real exams:

| | Synthetic Only | Synthetic + MIMIC |
|---|---|---|
| Data quality | Good patterns, but "too clean" | Real-world messiness, abbreviations, typos |
| Clinical variety | Limited to what GPT knows | Actual clinical scenarios doctors face |
| Expected accuracy | ~70-80% F1 | ~85-92% F1 |
| Production readiness | Proof of concept | Production-grade |

## Step-by-Step: How to Get MIMIC Access

### Step 1: Create a PhysioNet Account (5 minutes)
1. Go to https://physionet.org/register/
2. Fill in your name, email, institution
3. Verify your email

### Step 2: Complete CITI Training (3-4 hours, one-time)
This is the mandatory ethics/privacy training. PhysioNet requires it.

1. Go to https://about.citiprogram.org/
2. Create an account (it's free for this course)
3. Search for: **"Data or Specimens Only Research"** course
4. Complete all modules (mostly reading + quizzes)
5. You'll get a **completion certificate/report**

> **Tip**: This takes 3-4 hours but it's a one-time thing. You can pause and resume.

### Step 3: Submit Credentialing Application (10 minutes)
1. Log into PhysioNet
2. Go to: https://physionet.org/settings/credentialing/
3. Fill out the application:
   - **Research purpose**: "Training machine learning models for ICD-10/HCC code prediction from clinical text"
   - **Supervisor**: Your PI or yourself if you're independent
   - Upload your CITI certificate
4. Submit and wait for approval

> **Wait time**: Usually 1-5 business days. Sometimes same-day.

### Step 4: Sign the Data Use Agreement (2 minutes)
Once approved:
1. Go to https://physionet.org/content/mimiciv/3.1/ (MIMIC-IV)
2. Click "Access the files" → Sign the DUA
3. You now have access!

### Step 5: Download the Data

**Option A: Direct Download (Recommended for us)**
```bash
# Install PhysioNet tools
pip install wfdb

# Download just the tables we need (not the entire 7GB database)
wget -r -N -c -np --user YOUR_USERNAME --ask-password \
    https://physionet.org/files/mimiciv/3.1/hosp/diagnoses_icd.csv.gz

wget -r -N -c -np --user YOUR_USERNAME --ask-password \
    https://physionet.org/files/mimiciv/3.1/hosp/d_icd_diagnoses.csv.gz

# For clinical notes (MIMIC-IV-Note):
wget -r -N -c -np --user YOUR_USERNAME --ask-password \
    https://physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz
```

**Option B: Google BigQuery (No download needed)**
MIMIC is available on BigQuery for free:
1. Go to https://physionet.org/content/mimiciv/3.1/
2. Click "Cloud" → Link your Google Cloud project
3. Query directly in BigQuery

### Step 6: Place Data in Our Pipeline

Once downloaded, put the files here:
```
ra-training-data-factory/
  data/
    raw/
      mimic/
        diagnoses_icd.csv.gz     ← ICD-10 diagnosis codes per admission
        d_icd_diagnoses.csv.gz   ← ICD-10 code descriptions
        discharge.csv.gz         ← Discharge summary notes (the clinical text)
```

### Step 7: Enable MIMIC in Pipeline Config

Edit `config/pipeline_config.yaml`:
```yaml
mimic:
  enabled: true                          # ← Change from false to true
  data_dir: "data/raw/mimic"
  min_note_length: 100
  max_note_length: 10000
  icd_version: 10                        # MIMIC-IV uses ICD-10
```

### Step 8: Run the MIMIC Processing Step

```bash
python scripts/03_process_mimic.py
```

This will:
1. Load discharge notes from MIMIC
2. Match them with ICD-10 diagnosis codes
3. Map ICD-10 codes to HCC codes using our V28 label space
4. Create properly formatted training examples
5. Output: `data/intermediate/mimic_processed.jsonl`

### Step 9: Re-run Validation and Assembly

```bash
python scripts/05_validate_data.py   # Validates synthetic + MIMIC combined
python scripts/06_assemble_dataset.py # Creates final train/val/test splits
python scripts/07_generate_report.py  # Updated report
```

### Step 10: Retrain the Model

```bash
python training/train.py   # Now trained on synthetic + real data!
```

## What Files We Need from MIMIC

We only need **3 files** (not the entire database):

| File | Size | Contains |
|------|------|----------|
| `discharge.csv.gz` | ~1.5 GB | Discharge summary notes (clinical text) |
| `diagnoses_icd.csv.gz` | ~30 MB | ICD-10 codes assigned per admission |
| `d_icd_diagnoses.csv.gz` | ~1 MB | ICD-10 code descriptions |

Total: ~1.5 GB download → Will produce 50,000-100,000+ real training examples.

## Timeline Summary

| Step | Time | One-time? |
|------|------|-----------|
| PhysioNet account | 5 min | Yes |
| CITI training | 3-4 hours | Yes (good for 3 years) |
| Credentialing application | 10 min | Yes |
| Approval wait | 1-5 days | — |
| Data download | 20-30 min | Yes |
| Pipeline integration | 5 min | Already built |

**Total: ~4 hours of work + 1-5 days waiting for approval**

## Legal Notes

- MIMIC data is **free for research use**
- You signed a Data Use Agreement — data must stay on your systems
- Cannot share raw MIMIC data with others
- Trained models (weights) CAN be shared — they don't contain patient data
- Our pipeline already de-identifies and processes the data properly

## Alternative: MIMIC-III (Older but Faster Approval)

If MIMIC-IV takes too long, MIMIC-III is sometimes faster to get approved:
- https://physionet.org/content/mimiciii/1.4/
- Smaller dataset but still very valuable
- Same CITI training requirement
- Our pipeline handles both versions
