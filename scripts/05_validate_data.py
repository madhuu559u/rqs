"""Step 05: Validate all generated training data.

Runs a comprehensive quality assurance pipeline on all intermediate data
(synthetic_raw.jsonl + mimic_processed.jsonl if available):
  1. V28 compliance checking (ICD-10/HCC code validity)
  2. MEAT evidence detection (clinical completeness)
  3. Near-duplicate removal (TF-IDF cosine similarity)
  4. Quality scoring and low-quality filtering
  5. Negation verification for negative examples

Output: data/intermediate/synthetic_validated.jsonl

Estimated runtime: ~5 minutes.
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


def load_jsonl(filepath: Path) -> list[dict[str, Any]]:
    """Load examples from a JSONL file.

    Parameters
    ----------
    filepath : Path
        Path to the JSONL file.

    Returns
    -------
    list[dict]
        List of parsed JSON objects, one per line.
    """
    examples = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                examples.append(json.loads(line))
            except json.JSONDecodeError as e:
                logging.getLogger(__name__).warning(
                    "Skipping malformed JSON at %s:%d: %s", filepath, line_num, e
                )
    return examples


def save_jsonl(examples: list[dict[str, Any]], filepath: Path) -> None:
    """Save examples to a JSONL file.

    Parameters
    ----------
    examples : list[dict]
        List of examples to serialize.
    filepath : Path
        Output file path.
    """
    with open(filepath, "w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")


def main() -> None:
    setup_logging()
    logger = logging.getLogger(__name__)
    logger.info("=" * 70)
    logger.info("Step 05: Validate Training Data")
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
    validation_config = config.get("validation", {})
    intermediate_dir = PROJECT_ROOT / paths.get("intermediate_dir", "data/intermediate")
    output_dir = PROJECT_ROOT / paths.get("output_dir", "data/output")

    # ── 2. Load all intermediate data ────────────────────────────────────
    logger.info("Loading intermediate data...")

    all_examples: list[dict[str, Any]] = []

    # Load synthetic data (required)
    synthetic_path = intermediate_dir / "synthetic_raw.jsonl"
    if synthetic_path.exists():
        synthetic_examples = load_jsonl(synthetic_path)
        logger.info("Loaded %d synthetic examples from %s", len(synthetic_examples), synthetic_path)
        all_examples.extend(synthetic_examples)
    else:
        logger.warning(
            "Synthetic data not found at %s. "
            "Run Step 04 (04_generate_synthetic.py) first.",
            synthetic_path,
        )

    # Load MIMIC data (optional)
    mimic_path = intermediate_dir / "mimic_processed.jsonl"
    if mimic_path.exists():
        mimic_examples = load_jsonl(mimic_path)
        logger.info("Loaded %d MIMIC examples from %s", len(mimic_examples), mimic_path)
        all_examples.extend(mimic_examples)
    else:
        logger.info("No MIMIC processed data found (optional). Continuing without it.")

    if not all_examples:
        logger.error(
            "No intermediate data found to validate. "
            "Run Step 04 (and optionally Step 03) first."
        )
        sys.exit(1)

    logger.info("Total examples to validate: %d", len(all_examples))

    # ── Load label space for validation ──────────────────────────────────
    label_space_path = output_dir / "label_space.json"
    if not label_space_path.exists():
        logger.error(
            "label_space.json not found at %s. "
            "Run Step 02 (02_build_label_space.py) first.",
            label_space_path,
        )
        sys.exit(1)

    with open(label_space_path, "r", encoding="utf-8") as f:
        label_space = json.load(f)

    # ── 3. V28 Compliance Check ──────────────────────────────────────────
    logger.info("-" * 50)
    logger.info("Running V28 compliance checks...")
    validation_report: dict[str, Any] = {"steps": {}}

    try:
        from src.validation import V28ComplianceChecker

        compliance_checker = V28ComplianceChecker(label_space=label_space)
        compliance_report = compliance_checker.check_dataset(all_examples)

        validation_report["steps"]["v28_compliance"] = {
            "total": compliance_report["total"],
            "valid": compliance_report["valid"],
            "invalid": compliance_report["invalid"],
            "issue_count": len(compliance_report.get("issues", [])),
        }

        logger.info(
            "V28 compliance: %d/%d valid (%.1f%%), %d issues",
            compliance_report["valid"],
            compliance_report["total"],
            (compliance_report["valid"] / max(compliance_report["total"], 1)) * 100,
            len(compliance_report.get("issues", [])),
        )

        # Flag non-compliant examples rather than removing them
        invalid_indices = {
            issue["index"] for issue in compliance_report.get("issues", [])
        }
        for idx in invalid_indices:
            if idx < len(all_examples):
                all_examples[idx]["_v28_compliant"] = False

    except ImportError as e:
        logger.warning("V28ComplianceChecker not available: %s. Skipping.", e)
    except Exception as e:
        logger.warning("V28 compliance check failed: %s. Continuing.", e)

    # ── 4. MEAT Detection ────────────────────────────────────────────────
    logger.info("-" * 50)
    logger.info("Running MEAT evidence detection...")

    min_meat = validation_config.get("min_meat_elements", 2)

    try:
        from src.validation import MEATDetector

        meat_detector = MEATDetector()
        meat_pass = 0
        meat_fail = 0

        for example in all_examples:
            if not example.get("is_positive", False):
                continue  # MEAT only applies to positive examples

            text = example.get("text", "")
            meat_result = meat_detector.detect(text)
            example["_meat_detected"] = meat_result.get("elements_found", [])
            example["_meat_count"] = meat_result.get("element_count", 0)

            if example["_meat_count"] >= min_meat:
                meat_pass += 1
            else:
                meat_fail += 1

        validation_report["steps"]["meat_detection"] = {
            "pass": meat_pass,
            "fail": meat_fail,
            "min_required": min_meat,
        }

        logger.info(
            "MEAT detection: %d pass, %d fail (min %d elements required)",
            meat_pass, meat_fail, min_meat,
        )

    except ImportError as e:
        logger.warning("MEATDetector not available: %s. Skipping.", e)
    except Exception as e:
        logger.warning("MEAT detection failed: %s. Continuing.", e)

    # ── 5. Deduplication ─────────────────────────────────────────────────
    logger.info("-" * 50)
    logger.info("Running near-duplicate detection...")

    dedup_threshold = validation_config.get("dedup_similarity_threshold", 0.85)
    original_count = len(all_examples)

    try:
        from src.validation import Deduplicator

        deduplicator = Deduplicator(similarity_threshold=dedup_threshold)
        dedup_result = deduplicator.deduplicate(all_examples)
        # deduplicate() returns (deduplicated_list, stats_dict) tuple
        if isinstance(dedup_result, tuple):
            all_examples = dedup_result[0]
        else:
            all_examples = dedup_result
        duplicates_removed = original_count - len(all_examples)

        validation_report["steps"]["deduplication"] = {
            "original_count": original_count,
            "after_dedup": len(all_examples),
            "duplicates_removed": duplicates_removed,
            "threshold": dedup_threshold,
        }

        logger.info(
            "Deduplication: %d -> %d examples (%d duplicates removed, threshold=%.2f)",
            original_count, len(all_examples), duplicates_removed, dedup_threshold,
        )

    except ImportError as e:
        logger.warning("Deduplicator not available: %s. Skipping.", e)
    except Exception as e:
        logger.warning("Deduplication failed: %s. Continuing.", e)

    # ── 6. Quality Scoring ───────────────────────────────────────────────
    logger.info("-" * 50)
    logger.info("Running quality scoring...")

    min_quality = validation_config.get("min_quality_score", 0.5)

    try:
        from src.validation import QualityScorer

        scorer = QualityScorer()
        pre_filter_count = len(all_examples)

        for example in all_examples:
            score = scorer.score(example)
            example["_quality_score"] = score

        # Filter low quality
        all_examples = [
            ex for ex in all_examples if ex.get("_quality_score", 0) >= min_quality
        ]
        filtered_count = pre_filter_count - len(all_examples)

        # Compute score distribution
        scores = [ex.get("_quality_score", 0) for ex in all_examples]
        avg_score = sum(scores) / len(scores) if scores else 0

        validation_report["steps"]["quality_scoring"] = {
            "pre_filter": pre_filter_count,
            "post_filter": len(all_examples),
            "filtered_low_quality": filtered_count,
            "min_threshold": min_quality,
            "avg_score": round(avg_score, 3),
        }

        logger.info(
            "Quality scoring: %d -> %d examples (%d filtered below %.2f, avg=%.3f)",
            pre_filter_count, len(all_examples), filtered_count, min_quality, avg_score,
        )

    except ImportError as e:
        logger.warning("QualityScorer not available: %s. Skipping.", e)
    except Exception as e:
        logger.warning("Quality scoring failed: %s. Continuing.", e)

    # ── 7. Negation Check ────────────────────────────────────────────────
    logger.info("-" * 50)
    logger.info("Running negation checks on negative examples...")

    try:
        from src.validation import NegationChecker

        negation_checker = NegationChecker()
        negation_pass = 0
        negation_fail = 0

        for example in all_examples:
            if not isinstance(example, dict):
                continue
            if example.get("is_positive", True):
                continue  # Only check negatives

            is_valid, reason = negation_checker.check(example)
            example["_negation_valid"] = is_valid

            if is_valid:
                negation_pass += 1
            else:
                negation_fail += 1

        validation_report["steps"]["negation_check"] = {
            "pass": negation_pass,
            "fail": negation_fail,
        }

        logger.info(
            "Negation check: %d pass, %d fail", negation_pass, negation_fail
        )

    except ImportError as e:
        logger.warning("NegationChecker not available: %s. Skipping.", e)
    except Exception as e:
        logger.warning("Negation check failed: %s. Continuing.", e)

    # ── 8. Save validated data ───────────────────────────────────────────
    output_file = intermediate_dir / "synthetic_validated.jsonl"
    logger.info("Saving validated data to: %s", output_file)

    # Remove internal validation metadata before saving
    cleaned_examples = []
    for ex in all_examples:
        if not isinstance(ex, dict):
            continue
        cleaned = {k: v for k, v in ex.items() if not k.startswith("_")}
        cleaned_examples.append(cleaned)

    save_jsonl(cleaned_examples, output_file)
    logger.info("Saved %d validated examples.", len(cleaned_examples))

    # Save validation report
    report_path = intermediate_dir / "validation_report.json"
    validation_report["total_input"] = original_count
    validation_report["total_output"] = len(cleaned_examples)
    validation_report["retention_rate"] = round(
        len(cleaned_examples) / max(original_count, 1), 4
    )

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(validation_report, f, indent=2)
    logger.info("Validation report saved to: %s", report_path)

    # ── 9. Summary ───────────────────────────────────────────────────────
    elapsed = time.time() - start_time

    logger.info("=" * 70)
    logger.info("Step 05 Complete: Data Validation")
    logger.info("=" * 70)
    logger.info("Total time:           %.1f seconds", elapsed)
    logger.info("Input examples:       %d", original_count)
    logger.info("Output examples:      %d", len(cleaned_examples))
    logger.info("Retention rate:       %.1f%%", validation_report["retention_rate"] * 100)
    logger.info("")
    logger.info("Validation steps:")
    for step_name, step_data in validation_report.get("steps", {}).items():
        logger.info("  %-20s %s", step_name, step_data)
    logger.info("")
    logger.info("Output file:          %s", output_file)
    logger.info("Report file:          %s", report_path)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
