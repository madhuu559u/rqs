# MedInsight RA Training Data Factory

**Build world-class training data for ICD-10 → HCC risk adjustment ML models.**

This pipeline produces a gold-standard labeled dataset mapping clinical text → ICD-10-CM codes → HCC categories under the **CMS-HCC V28** model (100% effective PY2026, no V24 blending).

## Quick Start

```bash
# 1. Clone and install
git clone <repo-url>
cd ra-training-data-factory
pip install -e ".[dev]"
python -m spacy download en_core_web_sm

# 2. Configure
cp .env.example .env
# Edit .env: add your OPENAI_API_KEY

# 3. Run the full pipeline
python scripts/run_all.py
```

## What It Does

The pipeline pulls from 5 data sources to create a comprehensive training dataset:

| Source | Description | Required? |
|--------|-------------|-----------|
| CMS V28 | Official ICD→HCC mappings, coefficients, hierarchies | Yes |
| CDC ICD-10-CM | ~74,000 code descriptions | Yes |
| OpenAI 4o-mini | Synthetic clinical text generation | Yes |
| MIMIC-IV | Real clinical notes + ICD codes | Optional (requires DUA) |
| HuggingFace | ICD-10 terminology datasets | Optional |

## Pipeline Steps

| Step | Script | Time | Description |
|------|--------|------|-------------|
| 1 | `01_download_reference_data.py` | ~2 min | Download CMS + CDC + HF reference files |
| 2 | `02_build_label_space.py` | ~1 min | Build canonical RA label space (~7,770 codes → 115 HCCs) |
| 3 | `03_process_mimic.py` | ~10 min | Process MIMIC-IV (skip if unavailable) |
| 4 | `04_generate_synthetic.py` | **4-8 hours** | Generate synthetic clinical text via OpenAI |
| 5 | `05_validate_data.py` | ~5 min | Quality assurance: V28 compliance, MEAT, dedup |
| 6 | `06_assemble_dataset.py` | ~2 min | Combine, balance, split → train/val/test |
| 7 | `07_generate_report.py` | ~1 min | Generate visual quality report |

```bash
# Run step by step
python scripts/01_download_reference_data.py
python scripts/02_build_label_space.py
python scripts/03_process_mimic.py          # Skips gracefully if no MIMIC data
python scripts/04_generate_synthetic.py     # Supports --resume for checkpoint recovery
python scripts/05_validate_data.py
python scripts/06_assemble_dataset.py
python scripts/07_generate_report.py
```

## Output

After completion, the gold dataset is in `data/output/`:

```
data/output/
├── train.jsonl           # ~140K training examples
├── val.jsonl             # ~17.5K validation examples
├── test.jsonl            # ~17.5K test examples
├── label_space.json      # Canonical RA label space
├── dataset_stats.json    # Distribution and quality metrics
└── generation_report.html # Visual quality report
```

### Example Record

```json
{
  "id": "syn_E11.65_042",
  "text": "Patient with DM2, A1C 8.2 from last week. Increased metformin to 1000mg BID. Will recheck in 3 months. Also monitoring CKD stage 3, eGFR stable at 45.",
  "icd10_codes": ["E11.65"],
  "hcc_codes": ["HCC 37"],
  "is_positive": true,
  "source": "synthetic_openai",
  "note_style": "assessment",
  "meat_elements": ["E", "T"],
  "quality_score": 0.87
}
```

## Key Design Decisions

1. **Checkpoint Everything** — Step 4 takes hours. Saves after every HCC group. Resumes from failure.
2. **V28 Only** — PY2026 is 100% V28. Every code must be a valid V28 RA code.
3. **MEAT Required** — Every positive example shows valid clinical documentation evidence (Monitored, Evaluated, Assessed, Treated).
4. **Negatives Are Critical** — 20% negative examples: ruled-out, historical, bare problem lists, dropped V28 codes.
5. **Multi-Label Is Reality** — 25-30% of data has multiple ICD codes per example using realistic comorbidity clusters.
6. **Quality > Quantity** — Validate, deduplicate, score. 100K high-quality beats 500K noisy.

## Configuration

All settings are in `config/pipeline_config.yaml`:
- Paths, batch sizes, API rate limits
- Allocation tiers (examples per code)
- Validation thresholds
- Split ratios

Comorbidity clusters: `config/comorbidity_clusters.yaml`
V28 rules: `config/v28_rules.yaml`

## CMS Reference Data

The pipeline automatically downloads CMS V28 model software. If auto-download fails (CMS URLs change frequently):

1. Visit [CMS Risk Adjustors](https://www.cms.gov/medicare/health-plans/medicareadvtgspecratestats/risk-adjustors)
2. Download the CMS-HCC V28 model software ZIP
3. Place in `data/reference/`
4. See `data/reference/README.md` for details

**Fallback:** The `hccinfhir` Python package bundles CMS reference data:
```bash
pip install hccinfhir
```

## MIMIC-IV (Optional)

If you have MIMIC-IV access via PhysioNet DUA:

1. Place `discharge.csv` and `diagnoses_icd.csv` in `data/mimic/`
2. Set `MIMIC_DATA_PATH=data/mimic` in `.env`
3. Set `mimic.enabled: true` in `config/pipeline_config.yaml`

MIMIC examples go to the **test set only** for benchmarking (real data tests models trained on synthetic).

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Run specific test
pytest tests/test_meat_detector.py -v
```

## Requirements

- Python 3.10+
- OpenAI API key (for synthetic generation)
- ~$40-50 USD in OpenAI API credits (gpt-4o-mini)
- 6-8 hours for full synthetic generation run

## Project Structure

```
ra-training-data-factory/
├── config/                 # Pipeline configuration
├── data/                   # Reference, intermediate, and output data
├── src/
│   ├── reference/          # Step 1: CMS/CDC/HF data ingestion
│   ├── label_space/        # Step 2: Build RA label space
│   ├── mimic/              # Step 3: MIMIC-IV processing (optional)
│   ├── synthetic/          # Step 4: OpenAI synthetic generation
│   ├── validation/         # Step 5: Quality assurance
│   ├── assembly/           # Step 6: Combine, balance, split
│   └── reporting/          # Step 7: HTML quality report
├── scripts/                # Pipeline orchestration scripts
├── tests/                  # pytest test suite
└── notebooks/              # Jupyter analysis notebooks
```
