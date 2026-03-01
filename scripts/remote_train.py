#!/usr/bin/env python3
"""
Remote training script — runs on Lambda H100 instance.
Self-contained: installs deps, decompresses data, trains, saves results.

Usage: python remote_train.py [--epochs N] [--batch-size N]
"""
from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Ensure project root is on sys.path for ra_engine imports
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(_SCRIPT_DIR)
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)
os.chdir(_PROJECT_DIR)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("training.log"),
    ],
)
logger = logging.getLogger("remote_train")


def install_deps():
    """Install required packages."""
    logger.info("Installing dependencies...")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "torch>=2.1", "transformers>=4.36", "accelerate>=0.25",
        "pydantic>=2.0", "scikit-learn>=1.3", "pandas>=2.0",
        "numpy>=1.24", "tqdm>=4.65", "python-dotenv>=1.0",
        "pyyaml>=6.0", "openai>=1.40", "requests>=2.31",
    ])
    logger.info("Dependencies installed.")


def decompress_data(data_dir: Path):
    """Decompress .jsonl.gz files if .jsonl doesn't exist."""
    for gz_file in data_dir.glob("*.jsonl.gz"):
        jsonl_file = gz_file.with_suffix("")  # strip .gz
        if not jsonl_file.exists():
            logger.info("Decompressing %s...", gz_file.name)
            with gzip.open(gz_file, "rb") as f_in, open(jsonl_file, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
            logger.info("  -> %s (%.1f MB)", jsonl_file.name, jsonl_file.stat().st_size / 1e6)


def check_gpu():
    """Verify GPU is available."""
    import torch
    logger.info("PyTorch %s", torch.__version__)
    logger.info("CUDA available: %s", torch.cuda.is_available())
    if torch.cuda.is_available():
        logger.info("GPU: %s", torch.cuda.get_device_name(0))
        props = torch.cuda.get_device_properties(0)
        mem = getattr(props, "total_memory", None) or getattr(props, "total_mem", 0)
        logger.info("Memory: %.1f GB", mem / 1e9)
        logger.info("BF16: %s", torch.cuda.is_bf16_supported())
    else:
        logger.warning("No GPU detected! Training will be very slow.")


def train(args):
    """Run HCC predictor training."""
    from ra_engine.models.train_hcc import HCCTrainer, TrainConfig, HCCDataset
    from ra_engine.models.hcc_predictor import HCCPredictor, SectionAwareTokenizer
    from transformers import AutoTokenizer
    import torch

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load label mapping
    label_path = data_dir / "label_mapping.json"
    if not label_path.exists():
        # Build from data
        logger.info("Building label mapping from training data...")
        all_hccs = set()
        with open(data_dir / "train.jsonl") as f:
            for line in f:
                r = json.loads(line)
                all_hccs.update(r.get("hcc_codes", []))
        label_mapping = {str(i): hcc for i, hcc in enumerate(sorted(all_hccs))}
        with open(label_path, "w") as f:
            json.dump(label_mapping, f, indent=2)
    else:
        with open(label_path) as f:
            label_mapping = json.load(f)

    num_labels = len(label_mapping)
    logger.info("Label mapping: %d HCCs", num_labels)

    # Reverse mapping: hcc -> idx
    hcc_to_idx = {v: int(k) for k, v in label_mapping.items()}

    # Initialize tokenizer
    model_name = args.model_name
    logger.info("Loading tokenizer: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Build datasets
    logger.info("Loading training dataset...")
    train_dataset = HCCDataset(
        data_path=str(data_dir / "train.jsonl"),
        tokenizer=tokenizer,
        label_mapping=label_mapping,
        max_length=args.max_length,
    )
    logger.info("Training dataset: %d examples", len(train_dataset))

    logger.info("Loading validation dataset...")
    val_dataset = HCCDataset(
        data_path=str(data_dir / "val.jsonl"),
        tokenizer=tokenizer,
        label_mapping=label_mapping,
        max_length=args.max_length,
    )
    logger.info("Validation dataset: %d examples", len(val_dataset))

    # Initialize model
    logger.info("Initializing model...")
    model = HCCPredictor(
        model_name=model_name,
        num_labels=num_labels,
        chunk_size=args.max_length,
        dropout=0.15,
    )
    model._label_mapping = label_mapping

    # Training config
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        gradient_accumulation_steps=args.grad_accum,
        fp16=not use_bf16,
        bf16=use_bf16,
        early_stopping_patience=args.patience,
        label_smoothing=0.05,
        pos_weight_cap=10.0,
        output_dir=str(output_dir),
        checkpoint_every_n_epochs=1,
        log_every_n_steps=100,
    )

    logger.info("Training config: epochs=%d, batch=%d, lr=%s, grad_accum=%d, precision=%s",
                config.epochs, config.batch_size, config.learning_rate,
                config.gradient_accumulation_steps, "bf16" if use_bf16 else "fp16")

    # Train
    trainer = HCCTrainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        config=config,
    )

    start_time = time.time()
    result = trainer.train()
    elapsed = time.time() - start_time

    logger.info("=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("  Best epoch: %d", result.best_epoch)
    logger.info("  Best val F1: %.4f", result.best_val_f1)
    logger.info("  Checkpoint: %s", result.checkpoint_path)
    logger.info("  Duration: %.1f minutes", elapsed / 60)
    logger.info("=" * 60)

    # Save final results
    results = {
        "best_epoch": result.best_epoch,
        "best_val_f1": result.best_val_f1,
        "checkpoint_path": result.checkpoint_path,
        "duration_minutes": elapsed / 60,
        "config": {
            "model_name": model_name,
            "num_labels": num_labels,
            "epochs": config.epochs,
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "gradient_accumulation_steps": config.gradient_accumulation_steps,
            "precision": "bf16" if use_bf16 else "fp16",
        },
        "training_history": result.training_history,
    }
    with open(output_dir / "training_results.json", "w") as f:
        json.dump(results, f, indent=2)

    return result


def main():
    parser = argparse.ArgumentParser(description="Remote HCC Training")
    parser.add_argument("--data-dir", default="data/ra_engine/mimic")
    parser.add_argument("--output-dir", default="models/ra_engine/hcc_predictor")
    parser.add_argument("--model-name", default="emilyalsentzer/Bio_ClinicalBERT")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--skip-install", action="store_true")
    args = parser.parse_args()

    if not args.skip_install:
        install_deps()

    check_gpu()
    decompress_data(Path(args.data_dir))
    train(args)


if __name__ == "__main__":
    main()
