"""Select top 1000 ICD-10 codes and analyze data gaps.

After MIMIC extraction, this script:
  1. Counts code frequency from MIMIC data
  2. Combines with existing synthetic data counts
  3. Selects top 1000 most-used RA-relevant ICD-10 codes
  4. Reports gaps (codes needing more synthetic data to reach 50 examples)

Usage:
    python scripts/mimic/02_select_top_codes.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def count_codes_in_jsonl(filepath: Path) -> Counter:
    """Count ICD-10 code frequency in a JSONL file."""
    counter: Counter = Counter()
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ex = json.loads(line)
            if not ex.get("is_positive", False):
                continue
            for code in ex.get("icd10_codes", []):
                counter[code] += 1
    return counter


def main() -> None:
    parser = argparse.ArgumentParser(description="Select top 1000 ICD-10 codes")
    parser.add_argument("--top-k", type=int, default=1000, help="Number of top codes")
    parser.add_argument("--min-examples", type=int, default=50, help="Minimum examples per code")
    args = parser.parse_args()

    mimic_dir = PROJECT_ROOT / "data" / "mimic"
    output_dir = PROJECT_ROOT / "data" / "combined"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("TOP %d ICD-10 CODE SELECTION + GAP ANALYSIS", args.top_k)
    logger.info("=" * 70)

    # Load label space
    label_space_path = PROJECT_ROOT / "data" / "output" / "label_space.json"
    with open(label_space_path, "r", encoding="utf-8") as f:
        ls = json.load(f)
    all_ra_codes = ls.get("codes", {})
    icd10_to_hcc = {}
    icd10_descriptions = {}
    for code, info in all_ra_codes.items():
        hcc = info.get("hcc_code", "")
        if hcc:
            icd10_to_hcc[code] = hcc
        desc = info.get("description", "") or info.get("long_description", "")
        icd10_descriptions[code] = desc

    logger.info("Total RA-relevant ICD-10 codes: %d", len(all_ra_codes))

    # Count MIMIC data
    mimic_counts: Counter = Counter()
    mimic_raw = mimic_dir / "mimic_raw.jsonl"
    if mimic_raw.exists():
        mimic_counts = count_codes_in_jsonl(mimic_raw)
        logger.info("MIMIC codes found: %d unique, %d total occurrences",
                     len(mimic_counts), sum(mimic_counts.values()))
    else:
        logger.warning("No MIMIC data found at %s", mimic_raw)
        logger.warning("Run 01_extract_mimic.py first after placing MIMIC files in C:\\TEMP")

    # Count existing synthetic data
    synthetic_counts: Counter = Counter()
    for split in ["train.jsonl", "val.jsonl", "test.jsonl"]:
        split_path = PROJECT_ROOT / "data" / "output" / split
        if split_path.exists():
            synthetic_counts += count_codes_in_jsonl(split_path)
    logger.info("Existing synthetic codes: %d unique, %d total occurrences",
                 len(synthetic_counts), sum(synthetic_counts.values()))

    # Combined counts
    combined_counts: Counter = mimic_counts + synthetic_counts

    # Select top codes from combined pool (prioritize codes that exist in both)
    # Score: frequency in MIMIC (real) weighted higher + synthetic
    scored_codes = {}
    for code in all_ra_codes:
        mimic_n = mimic_counts.get(code, 0)
        synth_n = synthetic_counts.get(code, 0)
        # Weight MIMIC data 3x since it's real
        score = mimic_n * 3 + synth_n
        if score > 0:
            scored_codes[code] = {
                "score": score,
                "mimic_count": mimic_n,
                "synthetic_count": synth_n,
                "combined_count": mimic_n + synth_n,
                "hcc_code": icd10_to_hcc.get(code, ""),
                "description": icd10_descriptions.get(code, ""),
            }

    # Sort by score, take top K
    top_codes = sorted(
        scored_codes.items(),
        key=lambda x: x[1]["score"],
        reverse=True,
    )[:args.top_k]

    logger.info("-" * 70)
    logger.info("Selected top %d codes (from %d candidates)", len(top_codes), len(scored_codes))

    # Analyze gaps
    gaps = []
    well_covered = 0
    needs_synthetic = 0
    total_synthetic_needed = 0

    for code, info in top_codes:
        combined = info["combined_count"]
        shortfall = max(0, args.min_examples - combined)
        info["shortfall"] = shortfall

        if shortfall > 0:
            needs_synthetic += 1
            total_synthetic_needed += shortfall
            gaps.append({
                "code": code,
                "current_count": combined,
                "mimic_count": info["mimic_count"],
                "synthetic_count": info["synthetic_count"],
                "needed": shortfall,
                "hcc_code": info["hcc_code"],
                "description": info["description"],
            })
        else:
            well_covered += 1

    logger.info("=" * 70)
    logger.info("GAP ANALYSIS (target: %d examples per code)", args.min_examples)
    logger.info("=" * 70)
    logger.info("Well-covered (>= %d examples):  %d codes", args.min_examples, well_covered)
    logger.info("Need more data:                 %d codes", needs_synthetic)
    logger.info("Total synthetic examples needed: %d", total_synthetic_needed)
    logger.info("")

    # Show top 20 codes
    logger.info("Top 20 selected codes:")
    logger.info("  %-12s  %6s  %6s  %6s  %6s  %s", "ICD-10", "MIMIC", "Synth", "Total", "Need", "Description")
    logger.info("  %s", "-" * 80)
    for code, info in top_codes[:20]:
        shortfall = info["shortfall"]
        need_str = f"+{shortfall}" if shortfall > 0 else "OK"
        desc = info["description"][:40]
        logger.info("  %-12s  %6d  %6d  %6d  %6s  %s",
                     code, info["mimic_count"], info["synthetic_count"],
                     info["combined_count"], need_str, desc)

    # Show codes with biggest gaps
    gaps.sort(key=lambda x: x["needed"], reverse=True)
    logger.info("\nTop 20 codes with biggest gaps:")
    for g in gaps[:20]:
        logger.info("  %s: need +%d (have %d: %d MIMIC + %d synthetic) %s",
                     g["code"], g["needed"], g["current_count"],
                     g["mimic_count"], g["synthetic_count"],
                     g["description"][:35])

    # HCC coverage
    hcc_coverage = set()
    for code, info in top_codes:
        hcc = info["hcc_code"]
        if hcc:
            hcc_coverage.add(hcc)
    logger.info("\nHCC coverage: %d / 115 HCCs covered by top %d codes",
                 len(hcc_coverage), len(top_codes))

    # Save outputs
    # 1. Top codes list
    top_codes_dict = {code: info for code, info in top_codes}
    with open(output_dir / "top_codes.json", "w", encoding="utf-8") as f:
        json.dump(top_codes_dict, f, indent=2)

    # 2. Gap report (codes needing synthetic data)
    with open(output_dir / "gaps.json", "w", encoding="utf-8") as f:
        json.dump({
            "target_per_code": args.min_examples,
            "total_codes": len(top_codes),
            "well_covered": well_covered,
            "needs_synthetic": needs_synthetic,
            "total_synthetic_needed": total_synthetic_needed,
            "gaps": gaps,
        }, f, indent=2)

    # 3. Code-to-index mapping for training
    code_to_idx = {code: idx for idx, (code, _) in enumerate(top_codes)}
    with open(output_dir / "icd10_to_idx.json", "w", encoding="utf-8") as f:
        json.dump(code_to_idx, f, indent=2)

    logger.info("\nSaved:")
    logger.info("  Top codes:    %s", output_dir / "top_codes.json")
    logger.info("  Gap report:   %s", output_dir / "gaps.json")
    logger.info("  Code mapping: %s", output_dir / "icd10_to_idx.json")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
