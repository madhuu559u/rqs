"""Combine MIMIC + synthetic data into a unified training set.

Merges:
  1. MIMIC real data (from 01_extract_mimic.py)
  2. Existing synthetic data (from original pipeline)
  3. Gap-fill synthetic data (from 03_fill_gaps_synthetic.py)

Filters to top 1000 codes only, creates 80/10/10 train/val/test split,
and generates the final training-ready datasets.

Usage:
    python scripts/mimic/04_combine_and_split.py
"""

from __future__ import annotations

import argparse
import json
import logging
import random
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


def load_jsonl(filepath: Path) -> list[dict]:
    """Load examples from JSONL file."""
    examples = []
    if not filepath.exists():
        return examples
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                examples.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Combine and split data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--negative-ratio", type=float, default=0.15,
                        help="Fraction of negative examples to include")
    args = parser.parse_args()

    random.seed(args.seed)

    combined_dir = PROJECT_ROOT / "data" / "combined"
    combined_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("DATA COMBINATION + SPLIT")
    logger.info("=" * 70)

    # Load top codes
    top_codes_path = combined_dir / "icd10_to_idx.json"
    if not top_codes_path.exists():
        logger.error("Code mapping not found. Run 02_select_top_codes.py first.")
        sys.exit(1)

    with open(top_codes_path, "r", encoding="utf-8") as f:
        icd10_to_idx = json.load(f)
    top_code_set = set(icd10_to_idx.keys())
    logger.info("Top codes to include: %d", len(top_code_set))

    # Load label space for HCC mapping
    label_space_path = PROJECT_ROOT / "data" / "output" / "label_space.json"
    with open(label_space_path, "r", encoding="utf-8") as f:
        ls = json.load(f)
    icd10_to_hcc = {}
    for code, info in ls.get("codes", {}).items():
        hcc = info.get("hcc_code", "")
        if hcc:
            icd10_to_hcc[code] = hcc

    # Build HCC to idx mapping
    hcc_groups = ls.get("hcc_groups", {})
    hcc_labels = sorted(
        hcc_groups.keys(),
        key=lambda x: int(x.replace("HCC ", "").strip()),
    )
    hcc_to_idx = {hcc: idx for idx, hcc in enumerate(hcc_labels)}

    # Load all data sources
    # 1. MIMIC real data
    mimic_examples = load_jsonl(PROJECT_ROOT / "data" / "mimic" / "mimic_raw.jsonl")
    logger.info("MIMIC raw examples: %d", len(mimic_examples))

    # 2. Original synthetic data
    orig_synthetic = []
    for split in ["train.jsonl", "val.jsonl", "test.jsonl"]:
        orig_synthetic.extend(load_jsonl(PROJECT_ROOT / "data" / "output" / split))
    logger.info("Original synthetic examples: %d", len(orig_synthetic))

    # 3. Gap-fill synthetic data
    gap_fill = load_jsonl(combined_dir / "synthetic_gap_fill.jsonl")
    logger.info("Gap-fill synthetic examples: %d", len(gap_fill))

    # Process and normalize all examples
    all_positive = []
    all_negative = []
    source_counts = Counter()

    def process_example(ex: dict, source_label: str) -> dict | None:
        """Normalize an example and filter to top codes."""
        text = ex.get("text", "")
        if not text or len(text) < 50:
            return None

        is_positive = ex.get("is_positive", False)
        icd10_codes = ex.get("icd10_codes", [])

        if is_positive:
            # Filter to top codes only
            filtered_codes = [c for c in icd10_codes if c in top_code_set]
            if not filtered_codes:
                return None  # No top codes in this example

            # Get HCC codes
            hcc_codes = list(set(
                icd10_to_hcc.get(c, "")
                for c in filtered_codes
                if c in icd10_to_hcc
            ))
            hcc_codes = [h for h in hcc_codes if h]

            return {
                "id": ex.get("id", f"{source_label}_{id(ex)}"),
                "text": text[:3000],  # Cap text length
                "icd10_codes": filtered_codes,
                "hcc_codes": hcc_codes,
                "is_positive": True,
                "source": source_label,
            }
        else:
            # Negative example
            return {
                "id": ex.get("id", f"{source_label}_neg_{id(ex)}"),
                "text": text[:3000],
                "icd10_codes": [],
                "hcc_codes": [],
                "is_positive": False,
                "source": source_label,
            }

    # Process MIMIC
    for ex in mimic_examples:
        processed = process_example(ex, "mimic")
        if processed:
            if processed["is_positive"]:
                all_positive.append(processed)
                source_counts["mimic_positive"] += 1
            else:
                all_negative.append(processed)
                source_counts["mimic_negative"] += 1

    # Process original synthetic
    for ex in orig_synthetic:
        processed = process_example(ex, "synthetic-original")
        if processed:
            if processed["is_positive"]:
                all_positive.append(processed)
                source_counts["synthetic_positive"] += 1
            else:
                all_negative.append(processed)
                source_counts["synthetic_negative"] += 1

    # Process gap-fill synthetic
    for ex in gap_fill:
        processed = process_example(ex, "synthetic-gap-fill")
        if processed:
            if processed["is_positive"]:
                all_positive.append(processed)
                source_counts["gap_fill_positive"] += 1

    logger.info("-" * 50)
    logger.info("After processing:")
    for key, count in sorted(source_counts.items()):
        logger.info("  %s: %d", key, count)
    logger.info("Total positive: %d", len(all_positive))
    logger.info("Total negative: %d", len(all_negative))

    # Code coverage analysis
    code_counts: Counter = Counter()
    for ex in all_positive:
        for code in ex["icd10_codes"]:
            code_counts[code] += 1

    codes_50plus = sum(1 for c, n in code_counts.items() if n >= 50)
    codes_30plus = sum(1 for c, n in code_counts.items() if n >= 30)
    codes_20plus = sum(1 for c, n in code_counts.items() if n >= 20)
    codes_10plus = sum(1 for c, n in code_counts.items() if n >= 10)

    logger.info("\nCode coverage (top %d codes):", len(top_code_set))
    logger.info("  50+ examples: %d codes", codes_50plus)
    logger.info("  30+ examples: %d codes", codes_30plus)
    logger.info("  20+ examples: %d codes", codes_20plus)
    logger.info("  10+ examples: %d codes", codes_10plus)

    # Deduplicate by text similarity (simple: exact text match)
    seen_texts = set()
    deduped_positive = []
    for ex in all_positive:
        text_key = ex["text"][:200].lower().strip()
        if text_key not in seen_texts:
            seen_texts.add(text_key)
            deduped_positive.append(ex)

    deduped_negative = []
    for ex in all_negative:
        text_key = ex["text"][:200].lower().strip()
        if text_key not in seen_texts:
            seen_texts.add(text_key)
            deduped_negative.append(ex)

    logger.info("\nAfter deduplication:")
    logger.info("  Positive: %d -> %d", len(all_positive), len(deduped_positive))
    logger.info("  Negative: %d -> %d", len(all_negative), len(deduped_negative))

    # Calculate negative count
    target_negative = int(len(deduped_positive) * args.negative_ratio)
    random.shuffle(deduped_negative)
    selected_negative = deduped_negative[:target_negative]

    # Combine
    all_examples = deduped_positive + selected_negative
    random.shuffle(all_examples)

    logger.info("Final dataset: %d examples (%d positive + %d negative)",
                 len(all_examples), len(deduped_positive), len(selected_negative))

    # Split
    n = len(all_examples)
    n_test = int(n * args.test_ratio)
    n_val = int(n * args.val_ratio)
    n_train = n - n_val - n_test

    train_examples = all_examples[:n_train]
    val_examples = all_examples[n_train:n_train + n_val]
    test_examples = all_examples[n_train + n_val:]

    logger.info("Split: train=%d, val=%d, test=%d", len(train_examples), len(val_examples), len(test_examples))

    # Save
    for name, examples in [("train", train_examples), ("val", val_examples), ("test", test_examples)]:
        path = combined_dir / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for ex in examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        logger.info("Saved: %s (%d examples)", path, len(examples))

    # Save code mappings
    with open(combined_dir / "icd10_to_idx.json", "w", encoding="utf-8") as f:
        json.dump(icd10_to_idx, f, indent=2)
    with open(combined_dir / "hcc_to_idx.json", "w", encoding="utf-8") as f:
        json.dump(hcc_to_idx, f, indent=2)
    with open(combined_dir / "icd10_to_hcc.json", "w", encoding="utf-8") as f:
        json.dump(icd10_to_hcc, f, indent=2)

    # Save stats
    stats = {
        "total_examples": len(all_examples),
        "positive": len(deduped_positive),
        "negative": len(selected_negative),
        "train": len(train_examples),
        "val": len(val_examples),
        "test": len(test_examples),
        "unique_icd10_codes": len(code_counts),
        "codes_with_50_plus": codes_50plus,
        "codes_with_30_plus": codes_30plus,
        "codes_with_20_plus": codes_20plus,
        "source_breakdown": dict(source_counts),
        "top_20_codes": [
            {"code": code, "count": count}
            for code, count in code_counts.most_common(20)
        ],
    }
    with open(combined_dir / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    logger.info("\n" + "=" * 70)
    logger.info("COMBINATION COMPLETE")
    logger.info("=" * 70)
    logger.info("Dataset: %s", combined_dir)
    logger.info("Top codes: %d", len(top_code_set))
    logger.info("HCC codes: %d", len(hcc_to_idx))
    logger.info("Total examples: %d", len(all_examples))
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
