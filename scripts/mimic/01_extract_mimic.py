"""Extract clinical notes + ICD-10 codes from MIMIC-IV data.

Reads MIMIC-IV files from C:\\TEMP and produces paired (text, icd10_codes) examples.

MIMIC-IV files needed in C:\\TEMP:
  - diagnoses_icd.csv.gz (or .csv)  -> from hosp/ module
  - d_icd_diagnoses.csv.gz (or .csv) -> from hosp/ module
  - discharge.csv.gz (or .csv)       -> from note/ module

Output:
  data/mimic/mimic_raw.jsonl  -- all extracted examples

Usage:
    python scripts/mimic/01_extract_mimic.py
    python scripts/mimic/01_extract_mimic.py --mimic-dir C:\\TEMP
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def open_csv(filepath: Path):
    """Open a CSV file, handling .gz compression."""
    if filepath.suffix == ".gz":
        return gzip.open(filepath, "rt", encoding="utf-8")
    return open(filepath, "r", encoding="utf-8")


def find_file(directory: Path, base_names: list[str]) -> Path | None:
    """Find a file trying multiple name variants (with/without .gz, subdirectories)."""
    for name in base_names:
        # Direct in directory
        for ext in ["", ".gz"]:
            candidate = directory / f"{name}{ext}"
            if candidate.exists():
                return candidate
        # In hosp/ subdirectory
        for ext in ["", ".gz"]:
            candidate = directory / "hosp" / f"{name}{ext}"
            if candidate.exists():
                return candidate
        # In note/ subdirectory
        for ext in ["", ".gz"]:
            candidate = directory / "note" / f"{name}{ext}"
            if candidate.exists():
                return candidate
        # In mimic-iv subdirectories
        for subdir in ["mimic-iv", "mimiciv", "physionet"]:
            for module in ["hosp", "note", ""]:
                for ext in ["", ".gz"]:
                    candidate = directory / subdir / module / f"{name}{ext}"
                    if candidate.exists():
                        return candidate
    return None


def normalize_icd10(code: str) -> str:
    """Normalize ICD-10 code format (add dot if missing)."""
    code = code.strip().upper()
    # ICD-10 codes have a dot after 3rd character: E11.9, I50.22
    if len(code) > 3 and "." not in code:
        code = code[:3] + "." + code[3:]
    return code


def load_icd_descriptions(filepath: Path) -> dict[str, str]:
    """Load ICD-10 code descriptions from d_icd_diagnoses.csv."""
    descriptions = {}
    with open_csv(filepath) as f:
        reader = csv.DictReader(f)
        for row in reader:
            version = row.get("icd_version", "10")
            if str(version) != "10":
                continue
            code = normalize_icd10(row["icd_code"])
            title = row.get("long_title", "") or row.get("short_title", "")
            descriptions[code] = title
    logger.info("Loaded %d ICD-10 descriptions", len(descriptions))
    return descriptions


def load_diagnoses(filepath: Path) -> dict[int, list[str]]:
    """Load ICD-10 diagnoses per admission (hadm_id -> list of ICD-10 codes)."""
    diagnoses: dict[int, list[str]] = defaultdict(list)
    skipped_icd9 = 0
    total = 0

    with open_csv(filepath) as f:
        reader = csv.DictReader(f)
        for row in reader:
            total += 1
            version = row.get("icd_version", "10")
            if str(version) != "10":
                skipped_icd9 += 1
                continue
            hadm_id = int(row["hadm_id"])
            code = normalize_icd10(row["icd_code"])
            if code not in diagnoses[hadm_id]:
                diagnoses[hadm_id].append(code)

    logger.info(
        "Loaded diagnoses: %d admissions, %d total rows (%d ICD-9 skipped)",
        len(diagnoses), total, skipped_icd9,
    )
    return dict(diagnoses)


def load_discharge_notes(filepath: Path) -> dict[int, str]:
    """Load discharge notes per admission (hadm_id -> text)."""
    notes: dict[int, str] = {}
    total = 0

    with open_csv(filepath) as f:
        reader = csv.DictReader(f)
        for row in reader:
            total += 1
            hadm_id = int(row["hadm_id"])
            text = row.get("text", "")
            if not text or len(text) < 100:
                continue
            # Keep the longest note per admission
            if hadm_id not in notes or len(text) > len(notes[hadm_id]):
                notes[hadm_id] = text

    logger.info("Loaded %d discharge notes from %d rows", len(notes), total)
    return notes


def extract_clinical_sections(text: str) -> str:
    """Extract the most relevant clinical sections from a discharge note.

    Focuses on Assessment/Plan, History of Present Illness, and Discharge Diagnoses
    which contain the most ICD-10 relevant information.
    """
    # Try to find key sections
    sections_to_keep = [
        "ASSESSMENT AND PLAN",
        "ASSESSMENT/PLAN",
        "A/P:",
        "DISCHARGE DIAGNOSES",
        "DISCHARGE DIAGNOSIS",
        "PRINCIPAL DIAGNOSIS",
        "SECONDARY DIAGNOSES",
        "HISTORY OF PRESENT ILLNESS",
        "HPI:",
        "BRIEF HOSPITAL COURSE",
        "HOSPITAL COURSE",
    ]

    text_upper = text.upper()
    extracted_parts = []

    for section in sections_to_keep:
        idx = text_upper.find(section)
        if idx == -1:
            continue

        # Find the end of this section (next section header or max 2000 chars)
        section_text = text[idx:]
        # Look for next section header (line starting with uppercase word followed by colon or all caps line)
        lines = section_text.split("\n")
        section_lines = [lines[0]]
        for line in lines[1:]:
            stripped = line.strip()
            if not stripped:
                section_lines.append(line)
                continue
            # Stop at next section header
            if stripped.isupper() and len(stripped) > 5 and ":" not in stripped:
                break
            if stripped.endswith(":") and stripped[:-1].isupper():
                break
            section_lines.append(line)
            if len("\n".join(section_lines)) > 2000:
                break

        extracted_parts.append("\n".join(section_lines).strip())

    if extracted_parts:
        result = "\n\n".join(extracted_parts)
        # Cap at 3000 chars to keep manageable for BERT
        return result[:3000]

    # Fallback: return first 2000 chars
    return text[:2000]


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract MIMIC-IV data")
    parser.add_argument(
        "--mimic-dir", type=str, default="C:\\TEMP",
        help="Directory containing MIMIC-IV CSV/CSV.GZ files",
    )
    parser.add_argument(
        "--min-text-length", type=int, default=200,
        help="Minimum text length to include",
    )
    parser.add_argument(
        "--extract-sections", action="store_true", default=True,
        help="Extract key clinical sections instead of full note",
    )
    args = parser.parse_args()

    mimic_dir = Path(args.mimic_dir)
    output_dir = PROJECT_ROOT / "data" / "mimic"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("MIMIC-IV Data Extraction")
    logger.info("=" * 70)
    logger.info("Looking for MIMIC files in: %s", mimic_dir)

    # Find files
    diagnoses_file = find_file(mimic_dir, ["diagnoses_icd.csv"])
    descriptions_file = find_file(mimic_dir, ["d_icd_diagnoses.csv"])
    notes_file = find_file(mimic_dir, ["discharge.csv"])

    missing = []
    if not diagnoses_file:
        missing.append("diagnoses_icd.csv(.gz)")
    if not descriptions_file:
        missing.append("d_icd_diagnoses.csv(.gz)")
    if not notes_file:
        missing.append("discharge.csv(.gz)")

    if missing:
        logger.error("Missing MIMIC files in %s:", mimic_dir)
        for f in missing:
            logger.error("  - %s", f)
        logger.error("")
        logger.error("Please place these files in %s", mimic_dir)
        logger.error("Files can be from MIMIC-IV hosp/ and note/ modules.")
        logger.error("Both .csv and .csv.gz formats are supported.")
        sys.exit(1)

    logger.info("Found: %s", diagnoses_file.name)
    logger.info("Found: %s", descriptions_file.name)
    logger.info("Found: %s", notes_file.name)

    # Load data
    icd_descriptions = load_icd_descriptions(descriptions_file)
    diagnoses = load_diagnoses(diagnoses_file)
    notes = load_discharge_notes(notes_file)

    # Load our label space for RA-relevant codes
    label_space_path = PROJECT_ROOT / "data" / "output" / "label_space.json"
    ra_codes = set()
    icd10_to_hcc = {}
    if label_space_path.exists():
        with open(label_space_path, "r", encoding="utf-8") as f:
            ls = json.load(f)
        for code, info in ls.get("codes", {}).items():
            ra_codes.add(code)
            hcc = info.get("hcc_code", "")
            if hcc:
                icd10_to_hcc[code] = hcc
        logger.info("Loaded %d RA-relevant ICD-10 codes from label space", len(ra_codes))

    # Join: notes + diagnoses
    logger.info("-" * 50)
    logger.info("Joining notes with diagnoses...")

    examples = []
    stats = {
        "total_admissions_with_notes": 0,
        "admissions_with_icd10": 0,
        "admissions_with_ra_codes": 0,
        "total_icd10_codes_found": 0,
        "total_ra_codes_found": 0,
    }

    for hadm_id, text in notes.items():
        stats["total_admissions_with_notes"] += 1
        icd_codes = diagnoses.get(hadm_id, [])
        if not icd_codes:
            continue

        stats["admissions_with_icd10"] += 1

        # Filter to RA-relevant codes
        ra_icd_codes = [c for c in icd_codes if c in ra_codes]
        all_icd_codes = icd_codes  # Keep all for reference

        stats["total_icd10_codes_found"] += len(all_icd_codes)

        # Get HCC codes for RA codes
        hcc_codes = list(set(icd10_to_hcc.get(c, "") for c in ra_icd_codes if c in icd10_to_hcc))
        hcc_codes = [h for h in hcc_codes if h]

        if ra_icd_codes:
            stats["admissions_with_ra_codes"] += 1
            stats["total_ra_codes_found"] += len(ra_icd_codes)

        # Extract relevant sections if requested
        if args.extract_sections:
            clinical_text = extract_clinical_sections(text)
        else:
            clinical_text = text[:3000]

        if len(clinical_text) < args.min_text_length:
            continue

        # Build descriptions
        code_descriptions = {}
        for c in all_icd_codes:
            desc = icd_descriptions.get(c, "")
            if desc:
                code_descriptions[c] = desc

        example = {
            "id": f"mimic_{hadm_id}",
            "hadm_id": hadm_id,
            "text": clinical_text,
            "icd10_codes": ra_icd_codes,      # RA-relevant codes only
            "all_icd10_codes": all_icd_codes,  # All ICD-10 codes from admission
            "hcc_codes": hcc_codes,
            "is_positive": len(ra_icd_codes) > 0,
            "source": "mimic-iv",
            "code_descriptions": code_descriptions,
        }
        examples.append(example)

    # Sort by number of RA codes (most informative first)
    examples.sort(key=lambda x: len(x["icd10_codes"]), reverse=True)

    # Save
    output_path = output_dir / "mimic_raw.jsonl"
    with open(output_path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    logger.info("=" * 70)
    logger.info("EXTRACTION COMPLETE")
    logger.info("=" * 70)
    logger.info("Notes with ICD-10:       %d", stats["admissions_with_icd10"])
    logger.info("Notes with RA codes:     %d", stats["admissions_with_ra_codes"])
    logger.info("Total RA codes found:    %d", stats["total_ra_codes_found"])
    logger.info("Examples saved:          %d", len(examples))
    logger.info("Output: %s", output_path)
    logger.info("=" * 70)

    # Quick code frequency analysis
    from collections import Counter
    code_freq: Counter = Counter()
    for ex in examples:
        for c in ex["icd10_codes"]:
            code_freq[c] += 1

    logger.info("\nTop 20 ICD-10 codes in MIMIC data:")
    for code, count in code_freq.most_common(20):
        desc = icd_descriptions.get(code, "")[:45]
        hcc = icd10_to_hcc.get(code, "")
        logger.info("  %s  x%d  %s  %s", code, count, hcc, desc)

    logger.info("\nCodes with 50+ examples: %d", sum(1 for c, n in code_freq.items() if n >= 50))
    logger.info("Codes with 20+ examples: %d", sum(1 for c, n in code_freq.items() if n >= 20))
    logger.info("Codes with 10+ examples: %d", sum(1 for c, n in code_freq.items() if n >= 10))
    logger.info("Codes with 5+ examples:  %d", sum(1 for c, n in code_freq.items() if n >= 5))

    # Save frequency report
    freq_report = {
        "total_examples": len(examples),
        "unique_codes": len(code_freq),
        "code_frequencies": dict(code_freq.most_common()),
    }
    with open(output_dir / "mimic_code_frequencies.json", "w", encoding="utf-8") as f:
        json.dump(freq_report, f, indent=2)
    logger.info("Code frequency report: %s", output_dir / "mimic_code_frequencies.json")


if __name__ == "__main__":
    main()
