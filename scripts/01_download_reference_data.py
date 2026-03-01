"""Step 01: Download reference data from CMS, CDC, and HuggingFace.

Downloads and parses all reference files needed for the CMS-HCC V28
risk adjustment training data pipeline:
  - CMS model software (ICD-to-HCC mappings, coefficients, hierarchies, interactions)
  - CDC ICD-10-CM tabular list (code descriptions)
  - HuggingFace ICD-10 terminology datasets

Estimated runtime: ~2 minutes (network-dependent).
"""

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
    logger.info("Step 01: Download Reference Data")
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
    reference_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Reference directory: %s", reference_dir)

    summary: dict[str, str] = {}

    # ── 2. CMS: Download model software and extract mapping files ────────
    logger.info("-" * 50)
    logger.info("Downloading CMS-HCC V28 model software...")
    try:
        from src.reference import CMSDownloader, CMSParser

        cms_config = config.get("cms", {})
        cms_downloader = CMSDownloader(config=cms_config, output_dir=reference_dir)

        zip_path = cms_downloader.download_model_software()
        logger.info("CMS download complete: %s", zip_path)
        summary["cms_zip"] = str(zip_path)

        mapping_files = cms_downloader.extract_mapping_files(zip_path)
        logger.info("Extracted %d CMS mapping files:", len(mapping_files))
        for key, path in mapping_files.items():
            logger.info("  %-15s -> %s", key, path.name)
            summary[f"cms_{key}"] = str(path)

        # ── 4. Parse CMS files into clean CSVs ──────────────────────────
        logger.info("Parsing CMS mapping files into clean CSVs...")
        cms_parser = CMSParser(raw_dir=reference_dir / "raw", output_dir=reference_dir)
        cms_parsed = cms_parser.parse_all(mapping_files)
        logger.info("CMS parsing complete. Generated %d CSV files:", len(cms_parsed))
        for name, path in cms_parsed.items():
            logger.info("  %-30s -> %s", name, path.name)
            summary[f"cms_parsed_{name}"] = str(path)

    except ImportError as e:
        logger.error(
            "Failed to import CMS modules. Ensure src.reference is properly set up: %s", e
        )
        sys.exit(1)
    except RuntimeError as e:
        logger.error("CMS download failed: %s", e)
        logger.error(
            "You may need to download the CMS-HCC V28 model software manually. "
            "See the project README for instructions."
        )
        sys.exit(1)
    except Exception as e:
        logger.error("Unexpected error during CMS processing: %s", e, exc_info=True)
        sys.exit(1)

    # ── 3. CDC: Download ICD-10-CM tabular list ──────────────────────────
    logger.info("-" * 50)
    logger.info("Downloading CDC ICD-10-CM tabular list...")
    try:
        from src.reference import CDCDownloader, CDCParser

        cdc_config = config.get("cdc", {})
        cdc_downloader = CDCDownloader(config=cdc_config, output_dir=reference_dir)

        cdc_file = cdc_downloader.download_icd10_tabular()
        logger.info("CDC download complete: %s", cdc_file)
        summary["cdc_tabular"] = str(cdc_file)

        # ── 5. Parse CDC tabular list ────────────────────────────────────
        logger.info("Parsing CDC ICD-10-CM tabular list...")
        cdc_parser = CDCParser(raw_dir=reference_dir / "raw", output_dir=reference_dir)
        cdc_parsed = cdc_parser.parse(cdc_file)
        logger.info("CDC parsing complete: %s", cdc_parsed)
        summary["cdc_parsed"] = str(cdc_parsed)

    except ImportError as e:
        logger.error(
            "Failed to import CDC modules. Ensure src.reference is properly set up: %s", e
        )
        sys.exit(1)
    except RuntimeError as e:
        logger.error("CDC download failed: %s", e)
        logger.error(
            "You may need to download the ICD-10-CM tabular list manually. "
            "See the project README for instructions."
        )
        sys.exit(1)
    except Exception as e:
        logger.error("Unexpected error during CDC processing: %s", e, exc_info=True)
        sys.exit(1)

    # ── 6. HuggingFace: Load ICD-10 terminology datasets ────────────────
    logger.info("-" * 50)
    logger.info("Loading HuggingFace ICD-10 datasets...")
    try:
        from src.reference import HuggingFaceLoader

        hf_config = config.get("huggingface", {})
        hf_loader = HuggingFaceLoader(config=hf_config, output_dir=reference_dir)

        hf_datasets = hf_loader.load_all()
        logger.info("HuggingFace loading complete. %d datasets loaded:", len(hf_datasets))
        for name, path in hf_datasets.items():
            logger.info("  %-40s -> %s", name, path)
            summary[f"hf_{name}"] = str(path)

    except ImportError as e:
        logger.warning(
            "HuggingFace loader not available (optional dependency): %s. Skipping.", e
        )
    except Exception as e:
        logger.warning(
            "HuggingFace loading failed (non-critical): %s. "
            "The pipeline can continue without HuggingFace data.",
            e,
        )

    # ── 7. Summary ───────────────────────────────────────────────────────
    elapsed = time.time() - start_time
    logger.info("=" * 70)
    logger.info("Step 01 Complete: Reference Data Download")
    logger.info("=" * 70)
    logger.info("Total time: %.1f seconds", elapsed)
    logger.info("Files downloaded/generated:")
    for key, path in sorted(summary.items()):
        logger.info("  %-35s -> %s", key, path)
    logger.info("Reference directory: %s", reference_dir)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
