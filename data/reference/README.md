# Reference Data — Manual Download Instructions

If the automated downloaders fail (CMS/CDC URLs change frequently), download these files manually:

## CMS V28 Model Software

1. Go to: https://www.cms.gov/medicare/health-plans/medicareadvtgspecratestats/risk-adjustors
2. Look for "CMS-HCC Model Software" for the current payment year (2026)
3. Download the ZIP file containing the model software
4. Extract and place files in this directory

Key files needed from the ZIP:
- ICD-10 to CC Mapping file (crosswalk)
- HCC Coefficients/Factors file
- HCC Hierarchy file
- Disease Interaction terms file

## CDC ICD-10-CM Tabular List

1. Go to: https://www.cdc.gov/nchs/icd/icd-10-cm
2. Download the current fiscal year ICD-10-CM tabular list (XML or TXT format)
3. Place in this directory

## Alternative: hccinfhir Python package

The `hccinfhir` package bundles CMS reference data:
```bash
pip install hccinfhir
```
The pipeline will attempt to use this as a fallback if direct downloads fail.
