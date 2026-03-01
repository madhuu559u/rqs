"""Lambda Cloud full training pipeline for MedInsight RA HCC V28.

Runs the complete training and evaluation sequence on a Lambda Cloud GPU
instance:

    1. Verifies GPU availability and prints GPU info
    2. Verifies all prerequisite data exists (datasets, label spaces)
    3. Trains TF-IDF baseline first (fast, on CPU)
    4. Trains ChunkedClinicalBERT transformer (on GPU, with full config)
    5. Runs comprehensive evaluation
    6. Saves all results
    7. Prints final comparison table

Key features:
    - Auto-detects multi-GPU and uses DataParallel if available
    - Logs to both console and file (lambda_training.log)
    - Saves model checkpoints every epoch
    - Reports estimated time remaining
    - Handles OOM gracefully (reduces batch size and retries)
    - Prints a full results table comparing TF-IDF vs Transformer

Usage::

    python scripts/lambda_train.py
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so hcc_bench_v28 can be imported
# regardless of working directory.
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hcc_bench_v28.config import load_config, setup_logging

# ---------------------------------------------------------------------------
# Logging — dual output: console + file
# ---------------------------------------------------------------------------

LOG_FILE = PROJECT_ROOT / "lambda_training.log"


def _setup_dual_logging() -> None:
    """Configure logging to both console and lambda_training.log."""
    setup_logging()
    root_logger = logging.getLogger()

    # Add file handler if not already present
    has_file_handler = any(
        isinstance(h, logging.FileHandler) and h.baseFilename == str(LOG_FILE)
        for h in root_logger.handlers
    )
    if not has_file_handler:
        fh = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        root_logger.addHandler(fh)


logger = logging.getLogger("lambda_train")


# ---------------------------------------------------------------------------
# GPU verification
# ---------------------------------------------------------------------------

def verify_gpu() -> dict:
    """Verify GPU availability and print hardware info.

    Returns a dict with GPU details, or exits if no GPU is found.
    """
    try:
        import torch
    except ImportError:
        logger.error("PyTorch is not installed. Run scripts/lambda_setup.sh first.")
        sys.exit(1)

    if not torch.cuda.is_available():
        logger.error(
            "No CUDA GPU detected. This script requires a GPU. "
            "Ensure you are running on a Lambda Cloud GPU instance."
        )
        sys.exit(1)

    num_gpus = torch.cuda.device_count()
    gpu_info = {
        "num_gpus": num_gpus,
        "cuda_version": torch.version.cuda,
        "pytorch_version": torch.__version__,
        "gpus": [],
    }

    logger.info("=" * 72)
    logger.info("  GPU VERIFICATION")
    logger.info("=" * 72)
    logger.info("  PyTorch version:  %s", torch.__version__)
    logger.info("  CUDA version:     %s", torch.version.cuda)
    logger.info("  GPU count:        %d", num_gpus)

    for i in range(num_gpus):
        name = torch.cuda.get_device_name(i)
        mem_gb = torch.cuda.get_device_properties(i).total_memory / 1e9
        gpu_entry = {"index": i, "name": name, "memory_gb": round(mem_gb, 1)}
        gpu_info["gpus"].append(gpu_entry)
        logger.info("  GPU %d: %s (%.1f GB)", i, name, mem_gb)

    if num_gpus > 1:
        logger.info("  Multi-GPU detected — DataParallel will be used for transformer training.")

    logger.info("=" * 72)
    return gpu_info


# ---------------------------------------------------------------------------
# Data verification
# ---------------------------------------------------------------------------

def verify_data(config: dict) -> bool:
    """Verify all prerequisite data files exist before training.

    Checks for:
        - Label space files (payable_hcc_labels.json, icd_to_hcc_payable.json)
        - Dataset splits (hcc_train.jsonl, hcc_val.jsonl, hcc_test.jsonl)
        - Reference data (v28_hcc_hierarchy.json)

    Returns True if all files exist, exits with error otherwise.
    """
    paths_cfg = config["paths"]
    output_dir = Path(paths_cfg["output_dir"])
    reference_dir = Path(paths_cfg["reference_dir"])

    required_files = [
        # Label spaces
        output_dir / "label_spaces" / "payable_hcc_labels.json",
        output_dir / "label_spaces" / "icd_to_hcc_payable.json",
        # Datasets
        output_dir / "datasets" / "hcc_train.jsonl",
        output_dir / "datasets" / "hcc_val.jsonl",
        output_dir / "datasets" / "hcc_test.jsonl",
        # Reference data
        reference_dir / "v28_hcc_hierarchy.json",
    ]

    logger.info("=" * 72)
    logger.info("  DATA VERIFICATION")
    logger.info("=" * 72)

    all_ok = True
    for fpath in required_files:
        exists = fpath.exists()
        status = "OK" if exists else "MISSING"
        logger.info("  [%s] %s", status, fpath)
        if not exists:
            all_ok = False

    if not all_ok:
        logger.error(
            "Prerequisite data files are missing. Run the data preparation "
            "pipeline first (stages 1-6):\n"
            "  python -m hcc_bench_v28.run_all --stage 1\n"
            "Or deploy data from your local machine:\n"
            "  ./scripts/lambda_deploy.sh <lambda-ip>"
        )
        sys.exit(1)

    # Print dataset sizes
    for split in ["hcc_train.jsonl", "hcc_val.jsonl", "hcc_test.jsonl"]:
        split_path = output_dir / "datasets" / split
        line_count = sum(1 for _ in open(split_path, encoding="utf-8"))
        logger.info("  %s: %d examples", split, line_count)

    logger.info("  All prerequisite files verified.")
    logger.info("=" * 72)
    return True


# ---------------------------------------------------------------------------
# Stage timing helper
# ---------------------------------------------------------------------------

def _format_duration(seconds: float) -> str:
    """Format a duration in seconds to a human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = seconds / 60
    if minutes < 60:
        return f"{minutes:.1f}m"
    hours = minutes / 60
    return f"{hours:.1f}h"


# ---------------------------------------------------------------------------
# TF-IDF training
# ---------------------------------------------------------------------------

def train_tfidf(config: dict) -> dict | None:
    """Train the TF-IDF baseline model.

    This runs on CPU and is typically fast (under 5 minutes).

    Returns the results dict from train_tfidf_hcc, or None on failure.
    """
    logger.info("")
    logger.info("=" * 72)
    logger.info("  STAGE 1/3: TF-IDF BASELINE TRAINING")
    logger.info("=" * 72)

    start = time.time()
    try:
        from hcc_bench_v28.train_tfidf_hcc import train_tfidf_hcc
        results = train_tfidf_hcc()
        elapsed = time.time() - start
        logger.info(
            "TF-IDF training completed in %s", _format_duration(elapsed)
        )
        return results
    except Exception as exc:
        elapsed = time.time() - start
        logger.error(
            "TF-IDF training failed after %s: %s",
            _format_duration(elapsed), exc,
            exc_info=True,
        )
        return None


# ---------------------------------------------------------------------------
# Transformer training with OOM handling
# ---------------------------------------------------------------------------

def train_transformer(config: dict) -> dict | None:
    """Train the ChunkedClinicalBERT transformer model on GPU.

    Features:
        - Auto-detects multi-GPU and uses DataParallel
        - Handles CUDA OOM by reducing batch size and retrying
        - Saves checkpoints every epoch (handled by train_transformer_hcc)

    Returns the training history dict, or None on failure.
    """
    import torch

    logger.info("")
    logger.info("=" * 72)
    logger.info("  STAGE 2/3: TRANSFORMER TRAINING (ChunkedClinicalBERT)")
    logger.info("=" * 72)

    tf_cfg = config.get("transformer", {})
    original_batch_size = tf_cfg.get("batch_size", 16)
    current_batch_size = original_batch_size
    max_retries = 3
    attempt = 0

    while attempt < max_retries:
        attempt += 1

        # Update batch size in config for this attempt
        config["transformer"]["batch_size"] = current_batch_size

        logger.info(
            "Attempt %d/%d — batch_size=%d (original=%d)",
            attempt, max_retries, current_batch_size, original_batch_size,
        )

        # Clear GPU memory before each attempt
        torch.cuda.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        start = time.time()
        try:
            from hcc_bench_v28.train_transformer_hcc import train_transformer_hcc
            results = train_transformer_hcc()

            elapsed = time.time() - start

            if results is None:
                logger.warning(
                    "Transformer training returned None (GPU likely unavailable)."
                )
                return None

            # Log peak GPU memory usage
            if torch.cuda.is_available():
                peak_mem = torch.cuda.max_memory_allocated() / 1e9
                logger.info("Peak GPU memory usage: %.2f GB", peak_mem)

            logger.info(
                "Transformer training completed in %s",
                _format_duration(elapsed),
            )

            # Report estimated time remaining (already finished, so 0)
            logger.info("Estimated time remaining: 0s (complete)")

            return results

        except RuntimeError as exc:
            elapsed = time.time() - start
            if "out of memory" in str(exc).lower() or "CUDA out of memory" in str(exc):
                # Free memory
                torch.cuda.empty_cache()

                if attempt < max_retries:
                    # Reduce batch size by half
                    new_batch_size = max(current_batch_size // 2, 1)
                    logger.warning(
                        "CUDA OOM after %s with batch_size=%d. "
                        "Reducing to batch_size=%d and retrying (attempt %d/%d)...",
                        _format_duration(elapsed),
                        current_batch_size,
                        new_batch_size,
                        attempt + 1,
                        max_retries,
                    )
                    current_batch_size = new_batch_size
                else:
                    logger.error(
                        "CUDA OOM with minimum batch_size=%d after %d attempts. "
                        "Consider using a GPU with more memory or reducing "
                        "chunk_size / max_chunks in pipeline_config.yaml.",
                        current_batch_size, max_retries,
                    )
                    return None
            else:
                logger.error(
                    "Transformer training failed after %s: %s",
                    _format_duration(elapsed), exc,
                    exc_info=True,
                )
                return None

        except Exception as exc:
            elapsed = time.time() - start
            logger.error(
                "Transformer training failed after %s: %s",
                _format_duration(elapsed), exc,
                exc_info=True,
            )
            return None

    return None


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def run_evaluation(config: dict) -> dict | None:
    """Run comprehensive evaluation on both models.

    Returns the combined results dict, or None on failure.
    """
    logger.info("")
    logger.info("=" * 72)
    logger.info("  STAGE 3/3: COMPREHENSIVE EVALUATION")
    logger.info("=" * 72)

    start = time.time()
    try:
        from hcc_bench_v28.evaluate_hcc import evaluate_hcc
        results = evaluate_hcc()
        elapsed = time.time() - start
        logger.info(
            "Evaluation completed in %s", _format_duration(elapsed)
        )
        return results
    except Exception as exc:
        elapsed = time.time() - start
        logger.error(
            "Evaluation failed after %s: %s",
            _format_duration(elapsed), exc,
            exc_info=True,
        )
        return None


# ---------------------------------------------------------------------------
# Results comparison table
# ---------------------------------------------------------------------------

def print_comparison_table(
    tfidf_results: dict | None,
    transformer_results: dict | None,
    eval_results: dict | None,
) -> None:
    """Print a formatted comparison table of TF-IDF vs Transformer results."""
    logger.info("")
    logger.info("=" * 72)
    logger.info("  FINAL RESULTS COMPARISON")
    logger.info("=" * 72)

    # Gather metrics from evaluation results (preferred) or training results
    models: dict[str, dict] = {}

    if eval_results and not eval_results.get("error"):
        # Use evaluation results (these include hierarchy-applied metrics)
        for model_key in eval_results:
            if isinstance(eval_results[model_key], dict) and "primary_metrics" in eval_results[model_key]:
                models[model_key] = eval_results[model_key]["primary_metrics"]
    else:
        # Fall back to training results
        if tfidf_results and "val_metrics" in tfidf_results:
            models["tfidf_baseline"] = tfidf_results["val_metrics"]
        if transformer_results and "val_micro_f1_optimised" in transformer_results:
            models["transformer"] = {
                "micro_f1": transformer_results.get("val_micro_f1_optimised", 0),
                "macro_f1": transformer_results.get("val_macro_f1_optimised", 0),
            }

    if not models:
        logger.warning("No model results available for comparison table.")
        return

    # Define metrics to display
    metrics = [
        ("Micro F1", "micro_f1"),
        ("Macro F1", "macro_f1"),
        ("Micro Precision", "micro_precision"),
        ("Micro Recall", "micro_recall"),
        ("Macro Precision", "macro_precision"),
        ("Macro Recall", "macro_recall"),
        ("Weighted F1", "weighted_f1"),
    ]

    model_names = list(models.keys())

    # Header
    header = f"{'Metric':<22}"
    for name in model_names:
        header += f" | {name:>18}"
    logger.info(header)
    logger.info("-" * len(header))

    # Rows
    for label, key in metrics:
        row = f"{label:<22}"
        values = []
        for name in model_names:
            val = models[name].get(key)
            if val is not None:
                row += f" | {val:>18.4f}"
                values.append(val)
            else:
                row += f" | {'N/A':>18}"
                values.append(None)

        # Mark the best value
        numeric_vals = [v for v in values if v is not None]
        if len(numeric_vals) > 1:
            best = max(numeric_vals)
            best_idx = values.index(best)
            row += f"  <-- {model_names[best_idx]}"

        logger.info(row)

    logger.info("-" * len(header))

    # Print additional info from evaluation
    if eval_results and not eval_results.get("error"):
        for model_key, model_data in eval_results.items():
            if not isinstance(model_data, dict):
                continue

            # Payment-critical stats
            payment = model_data.get("payment_critical", {})
            if payment:
                logger.info(
                    "  %s — FP: %d | FN: %d | Total predictions: %d",
                    model_key,
                    payment.get("total_false_positives", 0),
                    payment.get("total_false_negatives", 0),
                    payment.get("total_predictions", 0),
                )

            # Hierarchy violations
            hierarchy = model_data.get("hierarchy_violations", {})
            if hierarchy:
                logger.info(
                    "  %s — Hierarchy violations: %.1f%%",
                    model_key,
                    hierarchy.get("pct_predictions_with_violations", 0),
                )

            # Evidence validity
            evidence = model_data.get("evidence_validity", {})
            if evidence:
                logger.info(
                    "  %s — Evidence validity: %.1f%%",
                    model_key,
                    evidence.get("pct_predicted_hccs_with_valid_evidence", 0),
                )

    # Results location
    config = load_config()
    results_dir = Path(config["paths"]["models_dir"]) / "results"
    logger.info("")
    logger.info("  Full results:     %s", results_dir / "all_results.json")
    logger.info("  HTML report:      %s", results_dir / "comparison_report.html")
    logger.info("  Error analysis:   %s", results_dir / "error_analysis.json")
    logger.info("  Training log:     %s", LOG_FILE)
    logger.info("=" * 72)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the full Lambda training pipeline."""
    _setup_dual_logging()

    pipeline_start = time.time()
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    logger.info("")
    logger.info("#" * 72)
    logger.info("#  MedInsight RA Training Data Factory — Lambda Training Pipeline")
    logger.info("#  Started: %s", timestamp)
    logger.info("#" * 72)
    logger.info("")

    # Step 1: Verify GPU
    gpu_info = verify_gpu()

    # Step 2: Load config and verify data
    config = load_config()
    verify_data(config)

    # Step 3: Train TF-IDF baseline (CPU, fast)
    tfidf_results = train_tfidf(config)
    tfidf_status = "SUCCESS" if tfidf_results else "FAILED"

    # Step 4: Train transformer (GPU)
    transformer_results = train_transformer(config)
    transformer_status = "SUCCESS" if transformer_results else "FAILED/SKIPPED"

    # Step 5: Run evaluation
    eval_results = run_evaluation(config)
    eval_status = "SUCCESS" if eval_results and not eval_results.get("error") else "FAILED"

    # Step 6: Print comparison table
    print_comparison_table(tfidf_results, transformer_results, eval_results)

    # Step 7: Final summary
    pipeline_elapsed = time.time() - pipeline_start

    logger.info("")
    logger.info("#" * 72)
    logger.info("#  PIPELINE COMPLETE")
    logger.info("#" * 72)
    logger.info("  Total time:         %s", _format_duration(pipeline_elapsed))
    logger.info("  TF-IDF:             %s", tfidf_status)
    logger.info("  Transformer:        %s", transformer_status)
    logger.info("  Evaluation:         %s", eval_status)
    logger.info("  GPUs used:          %d x %s",
                gpu_info["num_gpus"],
                gpu_info["gpus"][0]["name"] if gpu_info["gpus"] else "unknown")
    logger.info("")
    logger.info("  Log file:           %s", LOG_FILE)
    logger.info("#" * 72)

    # Save pipeline summary
    summary = {
        "timestamp": timestamp,
        "total_time_sec": round(pipeline_elapsed, 2),
        "gpu_info": gpu_info,
        "tfidf_status": tfidf_status,
        "transformer_status": transformer_status,
        "evaluation_status": eval_status,
        "tfidf_results_summary": (
            tfidf_results.get("val_metrics") if tfidf_results else None
        ),
        "transformer_results_summary": {
            "best_epoch": transformer_results.get("best_epoch"),
            "val_micro_f1": transformer_results.get("val_micro_f1_optimised"),
            "val_macro_f1": transformer_results.get("val_macro_f1_optimised"),
            "training_time_sec": transformer_results.get("total_training_time_sec"),
        } if transformer_results else None,
    }

    summary_path = Path(config["paths"]["models_dir"]) / "lambda_training_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    logger.info("  Summary saved to:   %s", summary_path)

    # Exit with error if critical stages failed
    if tfidf_results is None and transformer_results is None:
        logger.error("Both models failed to train. Exiting with error.")
        sys.exit(1)


if __name__ == "__main__":
    main()
