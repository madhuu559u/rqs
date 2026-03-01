"""Dataset statistics and label distribution analysis for MIMIC-IV HCC datasets.

Computes comprehensive statistics across train / val / test splits, including
HCC label distributions, ICD-10 code frequencies, multi-label analysis, and
per-split breakdowns.  Results are saved as JSON for auditing and downstream
report generation.

Example output::

    {
        "total_examples": 52000,
        "unique_patients": 31000,
        "train": {"n_examples": 36400, "n_patients": 21700, ...},
        "val": {"n_examples": 7800, "n_patients": 4650, ...},
        "test": {"n_examples": 7800, "n_patients": 4650, ...},
        "hcc_distribution": {"HCC19": 4200, "HCC85": 3100, ...},
        "icd10_distribution": {"E119": 2800, "I10": 2500, ...},
        "multi_label_stats": {"avg_hcc_per_admission": 2.3, ...},
        ...
    }
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


# ── Public API ────────────────────────────────────────────────────────────────


def compute_label_distribution(df: pd.DataFrame) -> dict[str, int]:
    """Compute frequency counts for each HCC code across the dataset.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with an ``hcc_codes`` column (list of HCC code strings).

    Returns
    -------
    dict[str, int]
        Mapping from HCC code to its occurrence count, sorted descending
        by frequency.
    """
    counter: Counter[str] = Counter()

    if "hcc_codes" not in df.columns:
        logger.warning("No 'hcc_codes' column in DataFrame; returning empty distribution.")
        return {}

    for hcc_list in df["hcc_codes"]:
        if isinstance(hcc_list, list):
            for hcc in hcc_list:
                counter[hcc] += 1

    # Sort descending by count
    sorted_dist = dict(counter.most_common())

    logger.info(
        "HCC label distribution: %d unique HCCs, %d total occurrences.",
        len(sorted_dist),
        sum(sorted_dist.values()),
    )
    return sorted_dist


def compute_icd10_distribution(df: pd.DataFrame) -> dict[str, int]:
    """Compute frequency counts for each ICD-10 code across the dataset.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with an ``icd_codes`` column (list of ICD-10 code strings).

    Returns
    -------
    dict[str, int]
        Mapping from ICD-10 code to its occurrence count, sorted descending
        by frequency.
    """
    counter: Counter[str] = Counter()

    if "icd_codes" not in df.columns:
        logger.warning("No 'icd_codes' column in DataFrame; returning empty distribution.")
        return {}

    for code_list in df["icd_codes"]:
        if isinstance(code_list, list):
            for code in code_list:
                counter[code] += 1

    sorted_dist = dict(counter.most_common())

    logger.info(
        "ICD-10 distribution: %d unique codes, %d total occurrences.",
        len(sorted_dist),
        sum(sorted_dist.values()),
    )
    return sorted_dist


def compute_multi_label_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Compute multi-label statistics for the dataset.

    Analyses how many HCC and ICD-10 codes appear per admission, the fraction
    of multi-label examples, and co-occurrence patterns.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with ``hcc_codes`` and/or ``icd_codes`` columns.

    Returns
    -------
    dict[str, Any]
        Multi-label statistics including averages, medians, and distributions.
    """
    stats: dict[str, Any] = {}

    if df.empty:
        return {
            "n_examples": 0,
            "avg_hcc_per_admission": 0.0,
            "avg_icd_per_admission": 0.0,
            "multi_hcc_pct": 0.0,
            "multi_icd_pct": 0.0,
            "hcc_count_distribution": {},
            "icd_count_distribution": {},
        }

    # HCC code counts per admission
    if "hcc_codes" in df.columns:
        hcc_counts = df["hcc_codes"].apply(
            lambda x: len(x) if isinstance(x, list) else 0
        )
        stats["avg_hcc_per_admission"] = round(float(hcc_counts.mean()), 2)
        stats["median_hcc_per_admission"] = int(hcc_counts.median())
        stats["max_hcc_per_admission"] = int(hcc_counts.max())
        stats["min_hcc_per_admission"] = int(hcc_counts.min())
        stats["multi_hcc_count"] = int((hcc_counts > 1).sum())
        stats["multi_hcc_pct"] = round(
            float((hcc_counts > 1).sum()) / len(df) * 100.0, 1
        )
        stats["zero_hcc_count"] = int((hcc_counts == 0).sum())
        stats["zero_hcc_pct"] = round(
            float((hcc_counts == 0).sum()) / len(df) * 100.0, 1
        )

        # Distribution of HCC counts (how many admissions have 0, 1, 2, ... HCCs)
        hcc_count_dist = Counter(int(c) for c in hcc_counts)
        stats["hcc_count_distribution"] = dict(sorted(hcc_count_dist.items()))
    else:
        stats["avg_hcc_per_admission"] = 0.0
        stats["multi_hcc_pct"] = 0.0
        stats["hcc_count_distribution"] = {}

    # ICD-10 code counts per admission
    if "icd_codes" in df.columns:
        icd_counts = df["icd_codes"].apply(
            lambda x: len(x) if isinstance(x, list) else 0
        )
        stats["avg_icd_per_admission"] = round(float(icd_counts.mean()), 2)
        stats["median_icd_per_admission"] = int(icd_counts.median())
        stats["max_icd_per_admission"] = int(icd_counts.max())
        stats["min_icd_per_admission"] = int(icd_counts.min())
        stats["multi_icd_count"] = int((icd_counts > 1).sum())
        stats["multi_icd_pct"] = round(
            float((icd_counts > 1).sum()) / len(df) * 100.0, 1
        )

        icd_count_dist = Counter(int(c) for c in icd_counts)
        stats["icd_count_distribution"] = dict(sorted(icd_count_dist.items()))
    else:
        stats["avg_icd_per_admission"] = 0.0
        stats["multi_icd_pct"] = 0.0
        stats["icd_count_distribution"] = {}

    stats["n_examples"] = len(df)

    return stats


def _compute_split_stats(df: pd.DataFrame, split_name: str) -> dict[str, Any]:
    """Compute detailed statistics for a single split.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame for one split.
    split_name : str
        Name of the split (e.g. ``"train"``).

    Returns
    -------
    dict[str, Any]
        Per-split statistics.
    """
    if df.empty:
        return {
            "n_examples": 0,
            "n_patients": 0,
            "n_admissions": 0,
            "unique_hccs": 0,
            "unique_icd10": 0,
            "avg_text_length": 0,
            "median_text_length": 0,
        }

    stats: dict[str, Any] = {
        "n_examples": len(df),
    }

    # Patient and admission counts
    if "subject_id" in df.columns:
        stats["n_patients"] = int(df["subject_id"].nunique())
    else:
        stats["n_patients"] = 0

    if "hadm_id" in df.columns:
        stats["n_admissions"] = int(df["hadm_id"].nunique())
    else:
        stats["n_admissions"] = stats["n_examples"]

    # Code counts
    if "hcc_codes" in df.columns:
        unique_hccs: set[str] = set()
        for hcc_list in df["hcc_codes"]:
            if isinstance(hcc_list, list):
                unique_hccs.update(hcc_list)
        stats["unique_hccs"] = len(unique_hccs)
    else:
        stats["unique_hccs"] = 0

    if "icd_codes" in df.columns:
        unique_icd: set[str] = set()
        for code_list in df["icd_codes"]:
            if isinstance(code_list, list):
                unique_icd.update(code_list)
        stats["unique_icd10"] = len(unique_icd)
    else:
        stats["unique_icd10"] = 0

    # Text length statistics
    if "text" in df.columns:
        text_lengths = df["text"].str.len()
        stats["avg_text_length"] = int(round(text_lengths.mean()))
        stats["median_text_length"] = int(text_lengths.median())
        stats["min_text_length"] = int(text_lengths.min())
        stats["max_text_length"] = int(text_lengths.max())
    else:
        stats["avg_text_length"] = 0
        stats["median_text_length"] = 0

    return stats


def compute_dataset_stats(splits: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Compute comprehensive statistics across all splits.

    Parameters
    ----------
    splits : dict[str, pd.DataFrame]
        ``{"train": DataFrame, "val": DataFrame, "test": DataFrame}`` from
        :func:`~ra_engine.mimic.split.patient_level_split`.

    Returns
    -------
    dict[str, Any]
        Comprehensive statistics dictionary with per-split breakdowns, global
        label distributions, multi-label analysis, and metadata.
    """
    # Combine all splits for global statistics
    all_dfs = [df for df in splits.values() if not df.empty]
    if not all_dfs:
        logger.warning("All splits are empty; returning minimal stats.")
        return _empty_stats()

    combined = pd.concat(all_dfs, ignore_index=True)

    stats: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_examples": len(combined),
    }

    # Unique patients
    if "subject_id" in combined.columns:
        stats["unique_patients"] = int(combined["subject_id"].nunique())
    else:
        stats["unique_patients"] = 0

    # Unique admissions
    if "hadm_id" in combined.columns:
        stats["unique_admissions"] = int(combined["hadm_id"].nunique())
    else:
        stats["unique_admissions"] = stats["total_examples"]

    # Per-split stats
    for split_name, split_df in splits.items():
        stats[split_name] = _compute_split_stats(split_df, split_name)

    # Global HCC distribution
    stats["hcc_distribution"] = compute_label_distribution(combined)
    stats["unique_hccs"] = len(stats["hcc_distribution"])

    # Global ICD-10 distribution
    stats["icd10_distribution"] = compute_icd10_distribution(combined)
    stats["unique_icd10_codes"] = len(stats["icd10_distribution"])

    # Multi-label stats
    stats["multi_label_stats"] = compute_multi_label_stats(combined)

    # Text length stats (global)
    if "text" in combined.columns:
        text_lengths = combined["text"].str.len()
        stats["text_stats"] = {
            "avg_length": int(round(text_lengths.mean())),
            "median_length": int(text_lengths.median()),
            "min_length": int(text_lengths.min()),
            "max_length": int(text_lengths.max()),
            "std_length": int(round(text_lengths.std())),
        }
    else:
        stats["text_stats"] = {}

    # HCC coverage per split (which HCCs appear where)
    stats["hcc_coverage_by_split"] = _compute_hcc_coverage_by_split(splits)

    # Top co-occurring HCC pairs
    stats["top_hcc_cooccurrences"] = _compute_hcc_cooccurrences(combined, top_n=20)

    logger.info(
        "Dataset stats computed: %d total examples, %d patients, "
        "%d unique HCCs, %d unique ICD-10 codes.",
        stats["total_examples"],
        stats["unique_patients"],
        stats["unique_hccs"],
        stats["unique_icd10_codes"],
    )

    return stats


def print_stats_summary(stats: dict[str, Any]) -> None:
    """Print a formatted summary of dataset statistics to the console.

    Parameters
    ----------
    stats : dict[str, Any]
        Statistics dictionary from :func:`compute_dataset_stats`.
    """
    sep = "=" * 70

    print(sep)
    print("MIMIC-IV HCC Dataset Statistics")
    print(sep)

    # Global overview
    print(f"\n{'--- Overview ---':^70}")
    print(f"  Total examples:       {stats.get('total_examples', 0):>10,}")
    print(f"  Unique patients:      {stats.get('unique_patients', 0):>10,}")
    print(f"  Unique admissions:    {stats.get('unique_admissions', 0):>10,}")
    print(f"  Unique HCC codes:     {stats.get('unique_hccs', 0):>10,}")
    print(f"  Unique ICD-10 codes:  {stats.get('unique_icd10_codes', 0):>10,}")

    # Per-split breakdown
    print(f"\n{'--- Split Breakdown ---':^70}")
    header = f"  {'Split':<10} {'Examples':>10} {'Patients':>10} {'HCCs':>8} {'ICD-10':>8}"
    print(header)
    print(f"  {'-' * (len(header) - 2)}")

    for split_name in ["train", "val", "test"]:
        split_stats = stats.get(split_name, {})
        if isinstance(split_stats, dict):
            print(
                f"  {split_name:<10} "
                f"{split_stats.get('n_examples', 0):>10,} "
                f"{split_stats.get('n_patients', 0):>10,} "
                f"{split_stats.get('unique_hccs', 0):>8,} "
                f"{split_stats.get('unique_icd10', 0):>8,}"
            )

    # Multi-label stats
    ml_stats = stats.get("multi_label_stats", {})
    if ml_stats:
        print(f"\n{'--- Multi-Label Analysis ---':^70}")
        print(f"  Avg HCC per admission:    {ml_stats.get('avg_hcc_per_admission', 0):.2f}")
        print(f"  Median HCC per admission: {ml_stats.get('median_hcc_per_admission', 0)}")
        print(f"  Multi-HCC admissions:     {ml_stats.get('multi_hcc_pct', 0):.1f}%")
        print(f"  Zero-HCC admissions:      {ml_stats.get('zero_hcc_pct', 0):.1f}%")
        print(f"  Avg ICD per admission:    {ml_stats.get('avg_icd_per_admission', 0):.2f}")
        print(f"  Multi-ICD admissions:     {ml_stats.get('multi_icd_pct', 0):.1f}%")

    # Text stats
    text_stats = stats.get("text_stats", {})
    if text_stats:
        print(f"\n{'--- Text Length ---':^70}")
        print(f"  Average:  {text_stats.get('avg_length', 0):>8,} chars")
        print(f"  Median:   {text_stats.get('median_length', 0):>8,} chars")
        print(f"  Min:      {text_stats.get('min_length', 0):>8,} chars")
        print(f"  Max:      {text_stats.get('max_length', 0):>8,} chars")

    # Top HCC codes
    hcc_dist = stats.get("hcc_distribution", {})
    if hcc_dist:
        print(f"\n{'--- Top 15 HCC Codes ---':^70}")
        print(f"  {'HCC Code':<15} {'Count':>10} {'Pct':>8}")
        print(f"  {'-' * 35}")
        total_hcc_occurrences = sum(hcc_dist.values())
        for i, (hcc, count) in enumerate(hcc_dist.items()):
            if i >= 15:
                break
            pct = count / total_hcc_occurrences * 100.0 if total_hcc_occurrences > 0 else 0.0
            print(f"  {hcc:<15} {count:>10,} {pct:>7.1f}%")

    # Top ICD-10 codes
    icd_dist = stats.get("icd10_distribution", {})
    if icd_dist:
        print(f"\n{'--- Top 15 ICD-10 Codes ---':^70}")
        print(f"  {'ICD-10 Code':<15} {'Count':>10} {'Pct':>8}")
        print(f"  {'-' * 35}")
        total_icd_occurrences = sum(icd_dist.values())
        for i, (code, count) in enumerate(icd_dist.items()):
            if i >= 15:
                break
            pct = count / total_icd_occurrences * 100.0 if total_icd_occurrences > 0 else 0.0
            print(f"  {code:<15} {count:>10,} {pct:>7.1f}%")

    # HCC coverage by split
    coverage = stats.get("hcc_coverage_by_split", {})
    if coverage:
        print(f"\n{'--- HCC Coverage by Split ---':^70}")
        for split_name in ["train", "val", "test"]:
            split_cov = coverage.get(split_name, {})
            n_hccs = split_cov.get("n_hccs", 0)
            pct = split_cov.get("coverage_pct", 0.0)
            print(f"  {split_name:<10} {n_hccs:>5} HCCs ({pct:.1f}% of total)")

    print(f"\n{sep}")


def save_stats(stats: dict[str, Any], output_path: str | Path) -> Path:
    """Save dataset statistics as a JSON file.

    Parameters
    ----------
    stats : dict[str, Any]
        Statistics dictionary from :func:`compute_dataset_stats`.
    output_path : str | Path
        Path where the JSON file will be written.

    Returns
    -------
    Path
        Absolute path to the saved file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False, default=str)

    size_kb = output_path.stat().st_size / 1024
    logger.info("Dataset stats saved to %s (%.1f KB).", output_path, size_kb)

    return output_path


# ── Private helpers ───────────────────────────────────────────────────────────


def _compute_hcc_coverage_by_split(
    splits: dict[str, pd.DataFrame],
) -> dict[str, dict[str, Any]]:
    """Compute which HCC codes appear in each split and overall coverage.

    Parameters
    ----------
    splits : dict[str, pd.DataFrame]
        The train / val / test split DataFrames.

    Returns
    -------
    dict[str, dict[str, Any]]
        Per-split coverage information.
    """
    # Collect all HCCs across all splits
    all_hccs: set[str] = set()
    split_hccs: dict[str, set[str]] = {}

    for split_name, df in splits.items():
        hccs: set[str] = set()
        if "hcc_codes" in df.columns:
            for hcc_list in df["hcc_codes"]:
                if isinstance(hcc_list, list):
                    hccs.update(hcc_list)
        split_hccs[split_name] = hccs
        all_hccs.update(hccs)

    total_unique = len(all_hccs)

    coverage: dict[str, dict[str, Any]] = {}
    for split_name, hccs in split_hccs.items():
        coverage[split_name] = {
            "n_hccs": len(hccs),
            "coverage_pct": round(
                len(hccs) / total_unique * 100.0 if total_unique > 0 else 0.0, 1
            ),
            "missing_hccs": sorted(all_hccs - hccs) if all_hccs - hccs else [],
        }

    coverage["total_unique_hccs"] = {"n_hccs": total_unique}

    return coverage


def _compute_hcc_cooccurrences(
    df: pd.DataFrame, top_n: int = 20
) -> list[dict[str, Any]]:
    """Compute the most frequent HCC code co-occurrence pairs.

    Parameters
    ----------
    df : pd.DataFrame
        Combined DataFrame with an ``hcc_codes`` column.
    top_n : int
        Number of top co-occurring pairs to return.

    Returns
    -------
    list[dict[str, Any]]
        List of ``{"hcc_a": str, "hcc_b": str, "count": int}`` dicts,
        sorted descending by count.
    """
    if "hcc_codes" not in df.columns:
        return []

    pair_counter: Counter[tuple[str, str]] = Counter()

    for hcc_list in df["hcc_codes"]:
        if not isinstance(hcc_list, list) or len(hcc_list) < 2:
            continue
        # Sort to ensure consistent pair ordering
        sorted_hccs = sorted(set(hcc_list))
        for i in range(len(sorted_hccs)):
            for j in range(i + 1, len(sorted_hccs)):
                pair_counter[(sorted_hccs[i], sorted_hccs[j])] += 1

    top_pairs = pair_counter.most_common(top_n)

    return [
        {"hcc_a": pair[0], "hcc_b": pair[1], "count": count}
        for pair, count in top_pairs
    ]


def _empty_stats() -> dict[str, Any]:
    """Return an empty statistics dictionary with all expected keys.

    Returns
    -------
    dict[str, Any]
        Minimal stats structure with zeroed values.
    """
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_examples": 0,
        "unique_patients": 0,
        "unique_admissions": 0,
        "unique_hccs": 0,
        "unique_icd10_codes": 0,
        "train": {"n_examples": 0, "n_patients": 0},
        "val": {"n_examples": 0, "n_patients": 0},
        "test": {"n_examples": 0, "n_patients": 0},
        "hcc_distribution": {},
        "icd10_distribution": {},
        "multi_label_stats": {},
        "text_stats": {},
        "hcc_coverage_by_split": {},
        "top_hcc_cooccurrences": [],
    }
