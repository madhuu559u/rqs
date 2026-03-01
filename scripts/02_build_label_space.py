"""Step 02: Build canonical CMS-HCC V28 label space.

Joins CMS reference data (ICD-to-HCC crosswalk, coefficients, hierarchies)
with CDC ICD-10-CM descriptions to produce the authoritative label_space.json
used by all downstream pipeline steps.

Output: data/output/label_space.json

Estimated runtime: ~1 minute.
"""

import json
import sys
import logging
import time
from pathlib import Path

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
    logger.info("Step 02: Build Label Space")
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
    reference_dir = PROJECT_ROOT / paths.get("reference_dir", "data/reference")
    output_dir = PROJECT_ROOT / paths.get("output_dir", "data/output")
    output_dir.mkdir(parents=True, exist_ok=True)

    if not reference_dir.is_dir():
        logger.error(
            "Reference directory not found: %s. "
            "Run Step 01 (01_download_reference_data.py) first.",
            reference_dir,
        )
        sys.exit(1)

    # ── 2. Create LabelSpaceBuilder ──────────────────────────────────────
    logger.info("Building CMS-HCC V28 label space from: %s", reference_dir)
    try:
        from src.label_space import LabelSpaceBuilder, V28Validator

        builder = LabelSpaceBuilder(reference_dir=reference_dir, output_dir=output_dir)
    except FileNotFoundError as e:
        logger.error("Reference directory issue: %s", e)
        logger.error("Run Step 01 (01_download_reference_data.py) first.")
        sys.exit(1)
    except ImportError as e:
        logger.error("Failed to import label_space modules: %s", e)
        sys.exit(1)

    # ── 3. Build label space (join CMS + CDC) ────────────────────────────
    try:
        label_space = builder.build()
    except FileNotFoundError as e:
        logger.error(
            "Required reference file not found: %s. "
            "Ensure Step 01 completed successfully and all CMS/CDC files were parsed.",
            e,
        )
        sys.exit(1)
    except ValueError as e:
        logger.error("Reference file format error: %s", e)
        sys.exit(1)
    except Exception as e:
        logger.error("Failed to build label space: %s", e, exc_info=True)
        sys.exit(1)

    # ── 4. Save label_space.json ─────────────────────────────────────────
    output_path = builder.save(label_space)
    logger.info("Label space saved to: %s", output_path)

    # ── 5. Validate with V28Validator ────────────────────────────────────
    logger.info("-" * 50)
    logger.info("Running V28 label space validation...")
    try:
        validator = V28Validator(label_space)

        # Quick validation: sample a few codes to verify lookups work
        codes_dict = label_space.get("codes", {})
        sample_codes = list(codes_dict.keys())[:10]
        if sample_codes:
            report = validator.validate_batch(sample_codes)
            logger.info("Quick validation on %d sample codes:", len(sample_codes))
            logger.info("  Valid:     %d", report["valid"])
            logger.info("  Invalid:   %d", report["invalid"])
            logger.info("  Malformed: %d", report["malformed"])

            if report["invalid"] > 0:
                logger.warning(
                    "Some sample codes failed validation! "
                    "Check the label space data for consistency."
                )
        else:
            logger.warning("No codes found in label space to validate.")

    except Exception as e:
        logger.warning("V28 validation encountered an issue: %s", e)
        logger.warning("Continuing — label space was still saved successfully.")

    # ── 6. Summary ───────────────────────────────────────────────────────
    elapsed = time.time() - start_time

    total_ra_codes = label_space.get("total_ra_codes", 0)
    total_payment_hccs = label_space.get("total_payment_hccs", 0)
    dropped_v24 = len(label_space.get("dropped_v24_codes", []))
    new_v28 = len(label_space.get("new_v28_codes", []))

    logger.info("=" * 70)
    logger.info("Step 02 Complete: Label Space Built")
    logger.info("=" * 70)
    logger.info("Total time:         %.1f seconds", elapsed)
    logger.info("Total RA codes:     %d", total_ra_codes)
    logger.info("Payment HCCs:       %d", total_payment_hccs)
    logger.info("Dropped V24 codes:  %d", dropped_v24)
    logger.info("New V28 codes:      %d", new_v28)
    logger.info("Output file:        %s", output_path)

    # Show HCC group summary
    hcc_groups = label_space.get("hcc_groups", {})
    if hcc_groups:
        code_counts = [g.get("code_count", 0) for g in hcc_groups.values()]
        logger.info(
            "HCC groups:         %d (codes per HCC: min=%d, max=%d, avg=%.1f)",
            len(hcc_groups),
            min(code_counts) if code_counts else 0,
            max(code_counts) if code_counts else 0,
            sum(code_counts) / len(code_counts) if code_counts else 0,
        )

    logger.info("=" * 70)


if __name__ == "__main__":
    main()
