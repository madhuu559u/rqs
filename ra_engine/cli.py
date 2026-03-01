"""
ra_engine CLI — exposes all pipeline commands.

Commands:
  ra-download-cms-v28   Download and validate CMS V28 reference artifacts
  ra-build-mimic-dataset  Build dataset from MIMIC-IV discharge notes
  ra-train-hcc          Train the multi-label HCC predictor
  ra-build-index        Build BM25/TF-IDF search index over ICD catalog
  ra-analyze <file>     Analyze a clinical note and produce strict JSON output
  ra-eval               Evaluate on MIMIC val/test set
  ra-prove              Run full system validation and proof
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ra_engine")


def _fail(msg: str) -> None:
    logger.error(msg)
    sys.exit(1)


def _check_env():
    """Verify required environment variables."""
    missing = []
    if not os.getenv("OPENAI_API_KEY"):
        missing.append("OPENAI_API_KEY")
    if missing:
        _fail(f"Missing required environment variables: {', '.join(missing)}")


# ── Commands ─────────────────────────────────────────────────


def cmd_download_cms_v28(args):
    """Download and validate CMS V28 reference artifacts."""
    from ra_engine.reference.cms_downloader import download_all
    from ra_engine.reference.cms_parser import load_bundle
    from ra_engine.reference.validators import validate_all

    output_dir = Path(args.output_dir)
    logger.info("Downloading CMS V28 artifacts to %s", output_dir)

    download_all(output_dir)

    logger.info("Parsing and validating...")
    bundle = load_bundle(output_dir)
    report = validate_all(bundle)

    if report.passed:
        logger.info("Validation PASSED. %d payment HCCs, %d ICD-to-HCC mappings.",
                     len(bundle.payable_hccs), len(bundle.icd_to_hcc))
    else:
        logger.warning("Validation ISSUES:\n%s", report)

    print(report)


def cmd_build_mimic_dataset(args):
    """Build dataset from MIMIC-IV discharge notes."""
    from ra_engine.mimic.build_dataset import build_dataset
    from ra_engine.mimic.split import patient_level_split, save_split_manifest
    from ra_engine.mimic.stats import compute_dataset_stats, print_stats_summary, save_stats
    from ra_engine.reference.cms_parser import load_bundle

    discharge_path = args.discharge or os.getenv("DISCHARGE_CSV")
    diagnoses_path = args.diagnoses or os.getenv("DIAGNOSES_ICD_CSV")
    icd_dict_path = args.icd_dict or os.getenv("ICD_DICTIONARY_CSV")

    if not discharge_path or not diagnoses_path:
        _fail("Provide --discharge and --diagnoses paths, or set DISCHARGE_CSV and DIAGNOSES_ICD_CSV env vars.")

    reference_dir = Path(args.reference_dir)
    bundle = load_bundle(reference_dir)
    icd_to_hcc_map = bundle.icd_to_hcc_map

    logger.info("Building dataset from MIMIC-IV...")
    df = build_dataset(discharge_path, diagnoses_path, icd_to_hcc_map, icd_dict_path)
    logger.info("Dataset built: %d examples", len(df))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = patient_level_split(df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
    save_split_manifest(splits, output_dir)

    stats = compute_dataset_stats(splits)
    print_stats_summary(stats)
    save_stats(stats, output_dir / "dataset_stats.json")

    logger.info("Dataset saved to %s", output_dir)


def cmd_train_hcc(args):
    """Train the multi-label HCC predictor."""
    from ra_engine.models.train_hcc import HCCTrainer, TrainConfig

    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        gradient_accumulation_steps=args.grad_accum,
        fp16=args.fp16,
        bf16=args.bf16,
        output_dir=args.output_dir,
        early_stopping_patience=args.patience,
    )

    logger.info("Training HCC predictor with config: %s", config)
    trainer = HCCTrainer.from_paths(
        train_path=args.train_data,
        val_path=args.val_data,
        label_mapping_path=args.label_mapping,
        config=config,
    )
    result = trainer.train()
    logger.info("Training complete. Best epoch=%d, best_val_f1=%.4f", result.best_epoch, result.best_val_f1)
    logger.info("Checkpoint saved to %s", result.checkpoint_path)


def cmd_build_index(args):
    """Build BM25/TF-IDF search index over ICD catalog."""
    from ra_engine.retrieval.icd_catalog import ICDCatalog
    from ra_engine.retrieval.index import ICDIndex

    reference_dir = Path(args.reference_dir)
    logger.info("Building ICD index from %s", reference_dir)

    catalog = ICDCatalog()
    catalog.load_from_csv(
        icd_to_hcc_path=reference_dir / "v28_icd_to_hcc.csv",
        descriptions_path=reference_dir / "icd10_descriptions.csv",
    )

    index = ICDIndex(catalog)
    index.build()

    if args.output:
        index.save(args.output)
        logger.info("Index saved to %s", args.output)

    logger.info("Index built: %d ICD codes indexed", len(catalog.entries))

    # Quick test query
    if args.test_query:
        results = index.search(args.test_query, top_k=5)
        print(f"\nTest query: '{args.test_query}'")
        for code, score in results:
            entry = catalog.get_by_code(code)
            desc = entry.description if entry else "?"
            print(f"  {code}: {desc} (score={score:.4f})")


def cmd_analyze(args):
    """Analyze a clinical note and produce strict JSON output."""
    _check_env()

    from ra_engine.inference.analyze import RAEngine

    input_path = Path(args.file)
    if not input_path.exists():
        _fail(f"Input file not found: {input_path}")

    note_text = input_path.read_text(encoding="utf-8")
    if not note_text.strip():
        _fail("Input file is empty.")

    engine = RAEngine(
        reference_dir=args.reference_dir,
        model_dir=args.model_dir if args.model_dir else None,
        cache_dir=args.cache_dir,
    )

    result = engine.analyze(note_text)

    output_json = json.dumps(result, indent=2, default=str)

    if args.output:
        Path(args.output).write_text(output_json, encoding="utf-8")
        logger.info("Output written to %s", args.output)
    else:
        print(output_json)


def cmd_eval(args):
    """Evaluate on MIMIC val/test set."""
    _check_env()

    from ra_engine.eval.runner import EvalRunner
    from ra_engine.inference.analyze import RAEngine
    from ra_engine.scoring.metrics import compute_all_metrics

    engine = RAEngine(
        reference_dir=args.reference_dir,
        model_dir=args.model_dir if args.model_dir else None,
        cache_dir=args.cache_dir,
    )

    runner = EvalRunner(
        analyze_fn=engine.analyze,
        output_dir=args.output_dir,
    )

    report = runner.run(
        dataset_path=args.dataset,
        split=args.split,
    )

    logger.info("Evaluation complete. Results saved to %s", args.output_dir)
    print(json.dumps(report.metrics, indent=2))


def cmd_prove(args):
    """Run full system validation and proof."""
    # Import and delegate to the prove_system script
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from prove_system import run_proof

    summary = run_proof(
        output_dir=args.output_dir,
        reference_dir=args.reference_dir,
    )

    if not summary.get("overall_passed"):
        sys.exit(1)


# ── Argument parser ──────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ra-engine",
        description="RA Engine — Risk Adjustment + HEDIS Analysis Pipeline",
    )
    sub = parser.add_subparsers(dest="command", help="Available commands")

    # download-cms-v28
    p = sub.add_parser("download-cms-v28", help="Download CMS V28 reference artifacts")
    p.add_argument("--output-dir", default="data/reference", help="Output directory")
    p.set_defaults(func=cmd_download_cms_v28)

    # build-mimic-dataset
    p = sub.add_parser("build-mimic-dataset", help="Build dataset from MIMIC-IV")
    p.add_argument("--discharge", help="Path to discharge.csv[.gz]")
    p.add_argument("--diagnoses", help="Path to diagnoses_icd.csv[.gz]")
    p.add_argument("--icd-dict", help="Path to d_icd_diagnoses.csv[.gz]")
    p.add_argument("--reference-dir", default="data/reference")
    p.add_argument("--output-dir", default="data/ra_engine/mimic")
    p.set_defaults(func=cmd_build_mimic_dataset)

    # train-hcc
    p = sub.add_parser("train-hcc", help="Train multi-label HCC predictor")
    p.add_argument("--train-data", required=True, help="Path to train JSONL")
    p.add_argument("--val-data", required=True, help="Path to val JSONL")
    p.add_argument("--label-mapping", help="Path to label_mapping.json")
    p.add_argument("--output-dir", default="models/ra_engine/hcc_predictor")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--fp16", action="store_true", default=True)
    p.add_argument("--bf16", action="store_true", default=False)
    p.add_argument("--patience", type=int, default=5)
    p.set_defaults(func=cmd_train_hcc)

    # build-index
    p = sub.add_parser("build-index", help="Build ICD TF-IDF search index")
    p.add_argument("--reference-dir", default="data/reference")
    p.add_argument("--output", help="Save index to file")
    p.add_argument("--test-query", help="Run test search query")
    p.set_defaults(func=cmd_build_index)

    # analyze
    p = sub.add_parser("analyze", help="Analyze a clinical note")
    p.add_argument("file", help="Path to clinical note text file")
    p.add_argument("--output", "-o", help="Output JSON file path")
    p.add_argument("--reference-dir", default="data/reference")
    p.add_argument("--model-dir", default=None)
    p.add_argument("--cache-dir", default="data/cache")
    p.set_defaults(func=cmd_analyze)

    # eval
    p = sub.add_parser("eval", help="Evaluate on test/val dataset")
    p.add_argument("--dataset", required=True, help="Path to evaluation JSONL")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--reference-dir", default="data/reference")
    p.add_argument("--model-dir", default=None)
    p.add_argument("--cache-dir", default="data/cache")
    p.add_argument("--output-dir", default="eval_output")
    p.set_defaults(func=cmd_eval)

    # prove
    p = sub.add_parser("prove", help="Run full system validation and proof")
    p.add_argument("--output-dir", default="artifacts/proof",
                   help="Base directory for proof artifacts")
    p.add_argument("--reference-dir", default="data/reference",
                   help="Path to CMS V28 reference data")
    p.set_defaults(func=cmd_prove)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    args.func(args)


# ── Entry points for pyproject.toml [project.scripts] ────


def cmd_download_cms_v28_entry():
    """Entry point for ra-download-cms-v28."""
    import argparse
    p = argparse.ArgumentParser(description="Download CMS V28 reference artifacts")
    p.add_argument("--output-dir", default="data/reference")
    args = p.parse_args()
    cmd_download_cms_v28(args)


def cmd_build_mimic_dataset_entry():
    """Entry point for ra-build-mimic-dataset."""
    import argparse
    p = argparse.ArgumentParser(description="Build dataset from MIMIC-IV")
    p.add_argument("--discharge", help="Path to discharge.csv[.gz]")
    p.add_argument("--diagnoses", help="Path to diagnoses_icd.csv[.gz]")
    p.add_argument("--icd-dict", help="Path to d_icd_diagnoses.csv[.gz]")
    p.add_argument("--reference-dir", default="data/reference")
    p.add_argument("--output-dir", default="data/ra_engine/mimic")
    args = p.parse_args()
    cmd_build_mimic_dataset(args)


def cmd_train_hcc_entry():
    """Entry point for ra-train-hcc."""
    import argparse
    p = argparse.ArgumentParser(description="Train multi-label HCC predictor")
    p.add_argument("--train-data", required=True)
    p.add_argument("--val-data", required=True)
    p.add_argument("--label-mapping")
    p.add_argument("--output-dir", default="models/ra_engine/hcc_predictor")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--fp16", action="store_true", default=True)
    p.add_argument("--bf16", action="store_true", default=False)
    p.add_argument("--patience", type=int, default=5)
    args = p.parse_args()
    cmd_train_hcc(args)


def cmd_build_index_entry():
    """Entry point for ra-build-index."""
    import argparse
    p = argparse.ArgumentParser(description="Build ICD TF-IDF search index")
    p.add_argument("--reference-dir", default="data/reference")
    p.add_argument("--output", help="Save index to file")
    p.add_argument("--test-query", help="Run test search query")
    args = p.parse_args()
    cmd_build_index(args)


def cmd_analyze_entry():
    """Entry point for ra-analyze."""
    import argparse
    p = argparse.ArgumentParser(description="Analyze a clinical note")
    p.add_argument("file", help="Path to clinical note text file")
    p.add_argument("--output", "-o")
    p.add_argument("--reference-dir", default="data/reference")
    p.add_argument("--model-dir", default=None)
    p.add_argument("--cache-dir", default="data/cache")
    args = p.parse_args()
    cmd_analyze(args)


def cmd_eval_entry():
    """Entry point for ra-eval."""
    import argparse
    p = argparse.ArgumentParser(description="Evaluate on test/val dataset")
    p.add_argument("--dataset", required=True)
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--reference-dir", default="data/reference")
    p.add_argument("--model-dir", default=None)
    p.add_argument("--cache-dir", default="data/cache")
    p.add_argument("--output-dir", default="eval_output")
    args = p.parse_args()
    cmd_eval(args)


if __name__ == "__main__":
    main()
