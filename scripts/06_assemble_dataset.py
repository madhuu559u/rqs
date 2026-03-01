"""Step 06: Assemble, balance, and split the final training dataset.

Combines all validated intermediate data sources, balances HCC representation,
enforces target ratios for negatives and multi-label examples, and produces
stratified train/val/test splits with no data leakage.

Outputs:
  - data/output/train.jsonl
  - data/output/val.jsonl
  - data/output/test.jsonl
  - data/output/dataset_stats.json

Estimated runtime: ~2 minutes.
"""

import json
import sys
import logging
import time
from pathlib import Path
from typing import Any

# ── Project root on sys.path ─────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import yaml
from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")


def setup_logging() -> None:
    """Configure logging to console and pipeline log file."""
    log_dir = PROJECT_ROOT / "data" / "intermediate"
    log_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_dir / "pipeline.log"),
        ],
    )


def main() -> None:
    setup_logging()
    logger = logging.getLogger(__name__)
    logger.info("=" * 70)
    logger.info("Step 06: Assemble Final Dataset")
    logger.info("=" * 70)

    start_time = time.time()

    # ── 1. Load pipeline config ──────────────────────────────────────────
    config_path = PROJECT_ROOT / "config" / "pipeline_config.yaml"
    if not config_path.exists():
        logger.error("Pipeline config not found: %s", config_path)
        sys.exit(1)

    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    paths = config.get("paths", {})
    assembly_config = config.get("assembly", {})
    intermediate_dir = PROJECT_ROOT / paths.get("intermediate_dir", "data/intermediate")
    output_dir = PROJECT_ROOT / paths.get("output_dir", "data/output")
    reference_dir = PROJECT_ROOT / paths.get("reference_dir", "data/reference")
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 2. Combine all sources ───────────────────────────────────────────
    logger.info("Combining data from all sources...")

    try:
        from src.assembly import DataCombiner, DatasetBalancer, DatasetSplitter, StatsGenerator

        combiner = DataCombiner(
            intermediate_dir=intermediate_dir,
            reference_dir=reference_dir,
        )
        all_examples = combiner.combine()
        logger.info("Combined %d examples from all sources.", len(all_examples))

    except ImportError as e:
        logger.warning(
            "Assembly modules not fully available: %s. "
            "Falling back to manual combination.",
            e,
        )
        all_examples = _manual_combine(intermediate_dir, logger)
        DatasetBalancer = None
        DatasetSplitter = None
        StatsGenerator = None

    if not all_examples:
        logger.error(
            "No examples found to assemble. "
            "Ensure Step 04 and Step 05 completed successfully."
        )
        sys.exit(1)

    # ── 3. Balance dataset ───────────────────────────────────────────────
    logger.info("-" * 50)
    logger.info("Balancing dataset...")

    if DatasetBalancer is not None:
        try:
            balancer = DatasetBalancer(config=assembly_config)
            balanced_examples = balancer.balance(all_examples)
            logger.info(
                "Balancing: %d -> %d examples.",
                len(all_examples), len(balanced_examples),
            )
        except Exception as e:
            logger.warning("Balancer failed: %s. Using unbalanced data.", e)
            balanced_examples = all_examples
    else:
        logger.info("DatasetBalancer not available. Using combined data as-is.")
        balanced_examples = all_examples

    # ── 4. Split into train/val/test ─────────────────────────────────────
    logger.info("-" * 50)
    logger.info("Creating train/val/test splits...")

    split_ratios = assembly_config.get("split_ratios", {"train": 0.80, "val": 0.10, "test": 0.10})

    if DatasetSplitter is not None:
        try:
            splitter = DatasetSplitter(config=assembly_config)
            splits = splitter.split(balanced_examples)
            splitter.save(splits, output_dir)
        except Exception as e:
            logger.warning("Splitter failed: %s. Using manual splitting.", e)
            splits = _manual_split(balanced_examples, split_ratios, output_dir, logger)
    else:
        splits = _manual_split(balanced_examples, split_ratios, output_dir, logger)

    # ── 5. Compute and save dataset statistics ───────────────────────────
    logger.info("-" * 50)
    logger.info("Computing dataset statistics...")

    if StatsGenerator is not None:
        try:
            stats_gen = StatsGenerator(output_dir=output_dir)
            stats = stats_gen.generate(splits)
            stats_gen.save(stats)
            logger.info("Dataset statistics saved.")
        except Exception as e:
            logger.warning("StatsGenerator failed: %s. Computing basic stats.", e)
            stats = _compute_basic_stats(splits, output_dir)
    else:
        stats = _compute_basic_stats(splits, output_dir)

    # ── 6. Summary ───────────────────────────────────────────────────────
    elapsed = time.time() - start_time

    logger.info("=" * 70)
    logger.info("Step 06 Complete: Dataset Assembly")
    logger.info("=" * 70)
    logger.info("Total time:           %.1f seconds", elapsed)
    logger.info("")
    logger.info("Split sizes:")
    for split_name in ["train", "val", "test"]:
        split_data = splits.get(split_name, [])
        count = len(split_data) if isinstance(split_data, list) else 0
        file_path = output_dir / f"{split_name}.jsonl"
        logger.info("  %-10s %6d examples  -> %s", split_name, count, file_path)

    total = sum(
        len(v) if isinstance(v, list) else 0 for v in splits.values()
    )
    logger.info("  %-10s %6d examples total", "TOTAL", total)

    # Log key metrics from stats
    if stats:
        logger.info("")
        logger.info("Key metrics:")
        for key in ["hcc_coverage", "negative_pct", "multilabel_pct", "unique_icd10_codes", "unique_hccs"]:
            if key in stats:
                logger.info("  %-25s %s", key, stats[key])

    logger.info("")
    logger.info("Output directory:     %s", output_dir)
    logger.info("=" * 70)


def _manual_combine(
    intermediate_dir: Path, logger: logging.Logger
) -> list[dict[str, Any]]:
    """Manually combine JSONL files when DataCombiner is not available."""
    all_examples = []

    # Load validated synthetic data
    validated_path = intermediate_dir / "synthetic_validated.jsonl"
    if validated_path.exists():
        with open(validated_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        all_examples.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        logger.info("Loaded %d validated synthetic examples.", len(all_examples))

    # Load MIMIC data
    mimic_path = intermediate_dir / "mimic_processed.jsonl"
    mimic_count = 0
    if mimic_path.exists():
        with open(mimic_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        all_examples.append(json.loads(line))
                        mimic_count += 1
                    except json.JSONDecodeError:
                        pass
        logger.info("Loaded %d MIMIC examples.", mimic_count)

    return all_examples


def _manual_split(
    examples: list[dict[str, Any]],
    split_ratios: dict[str, float],
    output_dir: Path,
    logger: logging.Logger,
) -> dict[str, list[dict[str, Any]]]:
    """Perform a simple random split when DatasetSplitter is not available."""
    import random

    random.seed(42)
    shuffled = list(examples)
    random.shuffle(shuffled)

    n = len(shuffled)
    train_end = int(n * split_ratios.get("train", 0.80))
    val_end = train_end + int(n * split_ratios.get("val", 0.10))

    splits = {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }

    # Save each split
    for split_name, split_data in splits.items():
        file_path = output_dir / f"{split_name}.jsonl"
        with open(file_path, "w", encoding="utf-8") as f:
            for example in split_data:
                f.write(json.dumps(example, ensure_ascii=False) + "\n")
        logger.info("Saved %s split: %d examples -> %s", split_name, len(split_data), file_path)

    return splits


def _compute_basic_stats(
    splits: dict[str, list[dict[str, Any]]], output_dir: Path
) -> dict[str, Any]:
    """Compute basic dataset statistics when StatsGenerator is not available."""
    all_examples = []
    for split_data in splits.values():
        if isinstance(split_data, list):
            all_examples.extend(split_data)

    total = len(all_examples)
    positives = sum(1 for ex in all_examples if ex.get("is_positive", False))
    negatives = total - positives

    # Collect unique codes and HCCs
    unique_icd10 = set()
    unique_hccs = set()
    multilabel = 0

    for ex in all_examples:
        icd_codes = ex.get("icd10_codes", [])
        hcc_codes = ex.get("hcc_codes", [])

        if isinstance(icd_codes, list):
            unique_icd10.update(icd_codes)
        if isinstance(hcc_codes, list):
            unique_hccs.update(hcc_codes)
            if len(hcc_codes) > 1:
                multilabel += 1

    stats: dict[str, Any] = {
        "total_examples": total,
        "positives": positives,
        "negatives": negatives,
        "negative_pct": round(negatives / max(total, 1) * 100, 1),
        "multilabel": multilabel,
        "multilabel_pct": round(multilabel / max(total, 1) * 100, 1),
        "unique_icd10_codes": len(unique_icd10),
        "unique_hccs": len(unique_hccs),
        "splits": {
            name: len(data) if isinstance(data, list) else 0
            for name, data in splits.items()
        },
    }

    # Save stats
    stats_path = output_dir / "dataset_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    logging.getLogger(__name__).info("Basic stats saved to: %s", stats_path)
    return stats


if __name__ == "__main__":
    main()
