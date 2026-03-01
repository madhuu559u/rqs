"""Step 03: Process MIMIC-IV clinical data (optional).

Extracts discharge notes and ICD-10 codes from MIMIC-IV, converts ICD-9
records where needed, splits clinical text into sentences, and filters to
risk-adjustable HCC codes for training data.

This step is OPTIONAL. If MIMIC-IV data is not available (mimic.enabled=false
in config or MIMIC_DATA_PATH not set), the step exits cleanly and the pipeline
continues without real clinical data.

Output: data/intermediate/mimic_processed.jsonl

Estimated runtime: ~10 minutes (with full MIMIC-IV data).
"""

import json
import os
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
    logger.info("Step 03: Process MIMIC-IV Data")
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
    mimic_config = config.get("mimic", {})
    intermediate_dir = PROJECT_ROOT / paths.get("intermediate_dir", "data/intermediate")
    intermediate_dir.mkdir(parents=True, exist_ok=True)

    # ── 2. Check if MIMIC data is available ──────────────────────────────
    mimic_enabled = mimic_config.get("enabled", False)
    mimic_data_path = os.environ.get("MIMIC_DATA_PATH", "")

    if not mimic_enabled:
        logger.info(
            "MIMIC processing is disabled in config (mimic.enabled=false). "
            "Skipping MIMIC-IV processing."
        )
        logger.info(
            "To enable: set mimic.enabled=true in pipeline_config.yaml "
            "and set MIMIC_DATA_PATH in .env"
        )
        logger.info("Step 03 skipped cleanly.")
        return

    if not mimic_data_path:
        mimic_data_path = str(PROJECT_ROOT / paths.get("mimic_dir", "data/mimic"))

    mimic_dir = Path(mimic_data_path)
    if not mimic_dir.is_dir():
        logger.info(
            "MIMIC data directory not found: %s. "
            "Skipping MIMIC-IV processing. "
            "The pipeline will continue without real clinical data.",
            mimic_dir,
        )
        logger.info("Step 03 skipped cleanly.")
        return

    logger.info("MIMIC data directory: %s", mimic_dir)

    # ── 3. Check for label space (needed for RA filtering) ───────────────
    output_dir = PROJECT_ROOT / paths.get("output_dir", "data/output")
    label_space_path = output_dir / "label_space.json"

    if not label_space_path.exists():
        logger.error(
            "label_space.json not found at %s. "
            "Run Step 02 (02_build_label_space.py) first.",
            label_space_path,
        )
        sys.exit(1)

    # ── 4. Extract discharge notes and ICD codes ─────────────────────────
    logger.info("-" * 50)
    logger.info("Extracting discharge notes and ICD codes from MIMIC-IV...")
    try:
        from src.mimic import MIMICExtractor, ICD9Converter, ClinicalSentenceSplitter, RAFilter

        extractor_config = {
            "discharge_csv": mimic_config.get("discharge_file", "discharge.csv"),
            "diagnoses_csv": mimic_config.get("diagnoses_file", "diagnoses_icd.csv"),
            "include_icd9": mimic_config.get("include_icd9_converted", True),
        }

        extractor = MIMICExtractor(mimic_dir=mimic_dir, config=extractor_config)
        mimic_df = extractor.extract()

        if mimic_df.empty:
            logger.warning(
                "MIMIC extraction returned no records. "
                "Check that MIMIC-IV files exist in %s",
                mimic_dir,
            )
            logger.info("Step 03 skipped — no MIMIC data extracted.")
            return

        logger.info("Extracted %d admission records from MIMIC-IV.", len(mimic_df))

    except ImportError as e:
        logger.error("Failed to import MIMIC modules: %s", e)
        sys.exit(1)
    except Exception as e:
        logger.error("MIMIC extraction failed: %s", e, exc_info=True)
        sys.exit(1)

    # ── 5. Convert ICD-9 codes where applicable ─────────────────────────
    if mimic_config.get("include_icd9_converted", True):
        logger.info("-" * 50)
        logger.info("Converting ICD-9 codes to ICD-10 via GEM mapping...")
        try:
            gem_path = mimic_dir / "2018_I9gem.txt"
            converter = ICD9Converter(gem_file_path=gem_path if gem_path.exists() else None)

            converted_count = 0
            for idx, row in mimic_df.iterrows():
                icd_version = row.get("icd_version")
                if icd_version == 9 or str(icd_version) == "9":
                    icd9_codes = row.get("icd10_codes", [])
                    if isinstance(icd9_codes, list):
                        all_icd10 = []
                        for code in icd9_codes:
                            mapped = converter.convert(code)
                            all_icd10.extend(mapped if mapped else [code])
                        mimic_df.at[idx, "icd10_codes"] = all_icd10
                        converted_count += 1

            logger.info("Converted ICD-9 codes in %d records.", converted_count)
        except Exception as e:
            logger.warning("ICD-9 conversion encountered errors: %s. Continuing.", e)

    # ── 6. Split clinical notes into sentences ───────────────────────────
    logger.info("-" * 50)
    logger.info("Splitting clinical notes into sentences...")
    try:
        splitter = ClinicalSentenceSplitter()
        sentence_counts = []

        for idx, row in mimic_df.iterrows():
            note_text = row.get("note_text", "")
            if note_text and isinstance(note_text, str):
                sentences = splitter.split(note_text)
                mimic_df.at[idx, "sentences"] = sentences
                sentence_counts.append(len(sentences))
            else:
                mimic_df.at[idx, "sentences"] = []
                sentence_counts.append(0)

        if sentence_counts:
            logger.info(
                "Sentence splitting complete: %d notes processed, "
                "avg %.1f sentences per note.",
                len(sentence_counts),
                sum(sentence_counts) / len(sentence_counts),
            )
    except Exception as e:
        logger.warning("Sentence splitting encountered errors: %s. Continuing.", e)

    # ── 7. Filter to RA codes and enrich with HCC metadata ──────────────
    logger.info("-" * 50)
    logger.info("Filtering to risk-adjustable codes and enriching with HCC data...")
    try:
        ra_filter = RAFilter(label_space_path=label_space_path)
        filtered_df = ra_filter.filter(mimic_df)
        examples = ra_filter.to_training_format(filtered_df)

        logger.info(
            "RA filtering complete: %d -> %d examples after filtering.",
            len(mimic_df),
            len(examples),
        )
    except Exception as e:
        logger.error("RA filtering failed: %s", e, exc_info=True)
        sys.exit(1)

    # ── 8. Save to data/intermediate/mimic_processed.jsonl ───────────────
    output_file = intermediate_dir / "mimic_processed.jsonl"
    logger.info("Saving processed MIMIC data to: %s", output_file)

    try:
        with open(output_file, "w", encoding="utf-8") as f:
            for example in examples:
                f.write(json.dumps(example, ensure_ascii=False) + "\n")
        logger.info("Saved %d examples to %s", len(examples), output_file)
    except Exception as e:
        logger.error("Failed to save MIMIC processed data: %s", e, exc_info=True)
        sys.exit(1)

    # ── 9. Summary ───────────────────────────────────────────────────────
    elapsed = time.time() - start_time

    # Collect statistics
    ra_codes_found = set()
    hccs_covered = set()
    for ex in examples:
        for code in ex.get("icd10_codes", []):
            ra_codes_found.add(code)
        for hcc in ex.get("hcc_codes", []):
            hccs_covered.add(hcc)

    logger.info("=" * 70)
    logger.info("Step 03 Complete: MIMIC-IV Processing")
    logger.info("=" * 70)
    logger.info("Total time:         %.1f seconds", elapsed)
    logger.info("Total examples:     %d", len(examples))
    logger.info("Unique RA codes:    %d", len(ra_codes_found))
    logger.info("HCCs covered:       %d", len(hccs_covered))
    logger.info("Output file:        %s", output_file)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
