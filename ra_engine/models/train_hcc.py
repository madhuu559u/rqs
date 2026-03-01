"""
Training loop for the multi-label HCC predictor.

Includes:
  - HCCDataset: reads JSONL (text + hcc_codes) and yields multi-hot labels.
  - TrainConfig: all hyperparameters as a frozen dataclass.
  - HCCTrainer: full training loop with mixed-precision, gradient
    accumulation, cosine warmup schedule, per-class pos_weight,
    early stopping, and checkpoint management.
  - TrainResult: structured output with best metrics and history.

Usage:
    from ra_engine.models.hcc_predictor import HCCPredictor
    from ra_engine.models.train_hcc import HCCTrainer, TrainConfig, HCCDataset

    model = HCCPredictor()
    train_ds = HCCDataset("train.jsonl", model._tokenizer, label_mapping, max_length=512)
    val_ds   = HCCDataset("val.jsonl",   model._tokenizer, label_mapping, max_length=512)
    config   = TrainConfig(epochs=15, batch_size=4)

    trainer = HCCTrainer(model, train_ds, val_ds, config)
    result  = trainer.train()
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import f1_score, precision_score, recall_score

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# TrainConfig
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    """All hyperparameters for HCC predictor training."""

    epochs: int = 15
    batch_size: int = 4
    learning_rate: float = 2e-5
    gradient_accumulation_steps: int = 16
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    fp16: bool = True
    bf16: bool = False
    early_stopping_patience: int = 5
    label_smoothing: float = 0.05
    pos_weight_cap: float = 10.0
    output_dir: str = "models/ra_engine/hcc_predictor"
    checkpoint_every_n_epochs: int = 1
    log_every_n_steps: int = 50

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# TrainResult
# ---------------------------------------------------------------------------
@dataclass
class TrainResult:
    """Structured training outcome."""

    best_epoch: int
    best_val_f1: float
    training_history: list[dict[str, Any]]
    checkpoint_path: str


# ---------------------------------------------------------------------------
# HCCDataset
# ---------------------------------------------------------------------------
class HCCDataset(Dataset):
    """PyTorch Dataset that reads JSONL with ``text`` and ``hcc_codes`` fields
    and returns tokenized input plus a multi-hot label vector.

    Expected JSONL format (one object per line)::

        {"text": "Patient has ...", "hcc_codes": ["HCC19", "HCC85"]}

    Parameters
    ----------
    data_path : str | Path
        Path to a ``.jsonl`` file.
    tokenizer : transformers.PreTrainedTokenizerBase
        Tokenizer instance (used for direct encoding, NOT section-aware chunking —
        chunking is handled at the model level during forward).
    label_mapping : dict[str, int]
        Maps HCC code string -> label index.
    max_length : int
        Maximum token length for the flat tokenization returned by this dataset.
        For long notes the model's SectionAwareTokenizer handles chunking during
        forward; this value controls the per-chunk token budget used at collation.
    """

    def __init__(
        self,
        data_path: str | Path,
        tokenizer: Any,
        label_mapping: dict[str, int],
        max_length: int = 512,
    ) -> None:
        self.data_path = Path(data_path)
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Normalise label_mapping to {hcc_code: int_index}
        # Input may be {str_idx: hcc_code} or {hcc_code: int_idx}
        if label_mapping:
            sample_val = next(iter(label_mapping.values()))
            if isinstance(sample_val, str):
                # Format: {"0": "HCC1", ...} -> invert to {"HCC1": 0, ...}
                self.label_mapping = {v: int(k) for k, v in label_mapping.items()}
            else:
                self.label_mapping = label_mapping
            self.num_labels = max(self.label_mapping.values()) + 1
        else:
            self.label_mapping = {}
            self.num_labels = 0

        self.samples: list[dict[str, Any]] = []
        self._load()

    # ------------------------------------------------------------------
    def _load(self) -> None:
        if not self.data_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {self.data_path}")

        skipped = 0
        with open(self.data_path, "r", encoding="utf-8") as fh:
            for line_num, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("Skipping malformed JSON at line %d in %s", line_num, self.data_path)
                    skipped += 1
                    continue

                text = record.get("text", "")
                hcc_codes = record.get("hcc_codes", [])

                if not text:
                    logger.debug("Skipping empty text at line %d", line_num)
                    skipped += 1
                    continue

                self.samples.append({"text": text, "hcc_codes": hcc_codes})

        logger.info(
            "Loaded %d samples from %s (skipped %d)",
            len(self.samples),
            self.data_path,
            skipped,
        )

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.samples[idx]
        text = sample["text"]
        hcc_codes = sample["hcc_codes"]

        # Tokenize (flat, no chunking — the model handles chunking in forward).
        encoded = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        # Multi-hot label vector.
        labels = torch.zeros(self.num_labels, dtype=torch.float)
        for code in hcc_codes:
            code_normalized = code.strip().upper()
            if code_normalized in self.label_mapping:
                labels[self.label_mapping[code_normalized]] = 1.0
            else:
                logger.debug("Unknown HCC code '%s' — skipping", code_normalized)

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": labels,
        }

    # ------------------------------------------------------------------
    def compute_pos_weights(self, cap: float = 10.0) -> torch.Tensor:
        """Compute per-class positive weights for BCEWithLogitsLoss.

        ``pos_weight[c] = min(neg_count_c / pos_count_c, cap)``

        Returns
        -------
        torch.Tensor of shape (num_labels,)
        """
        pos_counts = np.zeros(self.num_labels, dtype=np.float64)
        total = len(self.samples)

        for sample in self.samples:
            for code in sample["hcc_codes"]:
                code_normalized = code.strip().upper()
                idx = self.label_mapping.get(code_normalized)
                if idx is not None:
                    pos_counts[idx] += 1.0

        weights = np.ones(self.num_labels, dtype=np.float32)
        for i in range(self.num_labels):
            if pos_counts[i] > 0:
                neg_count = total - pos_counts[i]
                raw_weight = neg_count / pos_counts[i]
                weights[i] = min(raw_weight, cap)
            else:
                weights[i] = 1.0

        logger.info(
            "Pos weights — min: %.2f, max: %.2f, mean: %.2f, capped-at-max: %d",
            weights.min(),
            weights.max(),
            weights.mean(),
            int((weights >= cap).sum()),
        )
        return torch.tensor(weights, dtype=torch.float32)


# ---------------------------------------------------------------------------
# HCCTrainer
# ---------------------------------------------------------------------------
class HCCTrainer:
    """Training loop for HCCPredictor with all the production bells and
    whistles: mixed-precision, gradient accumulation, warmup cosine schedule,
    per-class weighted BCE loss, early stopping, and periodic checkpoints.

    Parameters
    ----------
    model : nn.Module
        An HCCPredictor (or compatible) model.
    train_dataset : HCCDataset
        Training split.
    val_dataset : HCCDataset
        Validation split.
    config : TrainConfig
        All hyperparameters.
    """

    def __init__(
        self,
        model: nn.Module,
        train_dataset: HCCDataset,
        val_dataset: HCCDataset,
        config: TrainConfig,
    ) -> None:
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.config = config

        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Device.
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        logger.info("Training device: %s", self.device)

        self.model.to(self.device)

        # Data loaders.
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
            drop_last=False,
        )
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=config.batch_size * 2,
            shuffle=False,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
        )

        # Loss function with per-class pos_weight.
        pos_weights = train_dataset.compute_pos_weights(cap=config.pos_weight_cap)
        pos_weights = pos_weights.to(self.device)
        self.criterion = nn.BCEWithLogitsLoss(
            pos_weight=pos_weights,
            reduction="mean",
        )

        # Label smoothing: soften targets from {0, 1} to {ls, 1-ls}.
        self.label_smoothing = config.label_smoothing

        # Optimizer.
        self.optimizer = self._build_optimizer()

        # Scheduler: linear warmup + cosine decay.
        total_steps = self._compute_total_steps()
        warmup_steps = int(total_steps * config.warmup_ratio)
        self.scheduler = self._build_scheduler(total_steps, warmup_steps)

        # Mixed precision.
        self.use_amp = False
        self.amp_dtype = torch.float32
        if self.device.type == "cuda":
            if config.bf16 and torch.cuda.is_bf16_supported():
                self.use_amp = True
                self.amp_dtype = torch.bfloat16
            elif config.fp16:
                self.use_amp = True
                self.amp_dtype = torch.float16

        self.scaler = torch.amp.GradScaler("cuda", enabled=(self.use_amp and self.amp_dtype == torch.float16))

        # Tracking.
        self.global_step = 0
        self.best_val_f1 = 0.0
        self.best_epoch = -1
        self.patience_counter = 0
        self.training_history: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def train(self) -> TrainResult:
        """Run the full training loop.

        Returns
        -------
        TrainResult
            Summary of training including best epoch, best F1, history, and
            checkpoint path.
        """
        logger.info("=" * 72)
        logger.info("Starting HCC predictor training")
        logger.info("  Epochs: %d", self.config.epochs)
        logger.info("  Batch size: %d (accum %d)", self.config.batch_size, self.config.gradient_accumulation_steps)
        logger.info("  Effective batch: %d", self.config.batch_size * self.config.gradient_accumulation_steps)
        logger.info("  Learning rate: %s", self.config.learning_rate)
        logger.info("  Train samples: %d", len(self.train_dataset))
        logger.info("  Val samples: %d", len(self.val_dataset))
        logger.info("  AMP: %s (dtype=%s)", self.use_amp, self.amp_dtype)
        logger.info("  Output dir: %s", self.output_dir)
        logger.info("=" * 72)

        train_start = time.time()

        for epoch in range(1, self.config.epochs + 1):
            epoch_start = time.time()

            train_metrics = self._train_epoch(epoch)
            val_metrics = self._validate(epoch)

            epoch_elapsed = time.time() - epoch_start

            # Assemble epoch record.
            epoch_record = {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
                "elapsed_seconds": round(epoch_elapsed, 1),
                "learning_rate": self.scheduler.get_last_lr()[0],
            }
            self.training_history.append(epoch_record)

            logger.info(
                "Epoch %d/%d — train_loss=%.4f  val_loss=%.4f  val_f1_micro=%.4f  "
                "val_f1_macro=%.4f  (%.0fs)",
                epoch,
                self.config.epochs,
                train_metrics["loss"],
                val_metrics["loss"],
                val_metrics["f1_micro"],
                val_metrics["f1_macro"],
                epoch_elapsed,
            )

            # Checkpoint.
            if epoch % self.config.checkpoint_every_n_epochs == 0:
                self._save_checkpoint(epoch, val_metrics)

            # Best model tracking.
            val_f1 = val_metrics["f1_micro"]
            if val_f1 > self.best_val_f1:
                self.best_val_f1 = val_f1
                self.best_epoch = epoch
                self.patience_counter = 0
                self._save_checkpoint(epoch, val_metrics, is_best=True)
                logger.info("  >> New best model (val_f1_micro=%.4f)", val_f1)
            else:
                self.patience_counter += 1

            # Early stopping.
            if self._early_stopping_check(val_f1):
                logger.info(
                    "Early stopping triggered at epoch %d (patience=%d)",
                    epoch,
                    self.config.early_stopping_patience,
                )
                break

        total_elapsed = time.time() - train_start
        logger.info("Training complete in %.1f seconds", total_elapsed)

        # Save training history.
        self._save_training_history()

        best_ckpt = str(self.output_dir / "best")
        return TrainResult(
            best_epoch=self.best_epoch,
            best_val_f1=self.best_val_f1,
            training_history=self.training_history,
            checkpoint_path=best_ckpt,
        )

    # ------------------------------------------------------------------
    # Train one epoch
    # ------------------------------------------------------------------
    def _train_epoch(self, epoch: int) -> dict[str, Any]:
        """Train for one epoch with gradient accumulation and mixed precision.

        Returns a dict with ``loss`` and aggregate metrics.
        """
        self.model.train()
        running_loss = 0.0
        num_batches = 0
        all_preds: list[np.ndarray] = []
        all_labels: list[np.ndarray] = []

        self.optimizer.zero_grad()

        for step, batch in enumerate(self.train_loader, start=1):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)

            # Label smoothing.
            if self.label_smoothing > 0:
                labels = labels * (1.0 - self.label_smoothing) + self.label_smoothing * 0.5

            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                logits = self.model(input_ids, attention_mask)
                loss = self.criterion(logits, labels)
                loss = loss / self.config.gradient_accumulation_steps

            self.scaler.scale(loss).backward()

            # Track.
            running_loss += loss.item() * self.config.gradient_accumulation_steps
            num_batches += 1

            with torch.no_grad():
                preds = (torch.sigmoid(logits) >= 0.5).cpu().numpy()
                # Undo smoothing for metric targets.
                true = (batch["labels"].numpy() >= 0.5).astype(np.float32)
                all_preds.append(preds)
                all_labels.append(true)

            # Gradient accumulation step.
            if step % self.config.gradient_accumulation_steps == 0 or step == len(self.train_loader):
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1

                if self.global_step % self.config.log_every_n_steps == 0:
                    avg = running_loss / num_batches
                    lr = self.scheduler.get_last_lr()[0]
                    logger.info(
                        "  [Epoch %d] step %d/%d — loss=%.4f  lr=%.2e",
                        epoch,
                        step,
                        len(self.train_loader),
                        avg,
                        lr,
                    )

        avg_loss = running_loss / max(num_batches, 1)
        all_preds_np = np.concatenate(all_preds, axis=0)
        all_labels_np = np.concatenate(all_labels, axis=0)

        metrics = self._compute_classification_metrics(all_labels_np, all_preds_np)
        metrics["loss"] = avg_loss
        return metrics

    # ------------------------------------------------------------------
    # Validate
    # ------------------------------------------------------------------
    def _validate(self, epoch: int) -> dict[str, Any]:
        """Run validation and compute per-class and aggregate metrics.

        Returns a dict with ``loss``, aggregate metrics, and ``per_hcc_f1``.
        """
        self.model.eval()
        running_loss = 0.0
        num_batches = 0
        all_preds: list[np.ndarray] = []
        all_labels: list[np.ndarray] = []

        with torch.no_grad():
            for batch in self.val_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                with torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.use_amp,
                ):
                    logits = self.model(input_ids, attention_mask)
                    loss = self.criterion(logits, labels)

                running_loss += loss.item()
                num_batches += 1

                preds = (torch.sigmoid(logits) >= 0.5).cpu().numpy()
                all_preds.append(preds)
                all_labels.append(labels.cpu().numpy())

        avg_loss = running_loss / max(num_batches, 1)
        all_preds_np = np.concatenate(all_preds, axis=0)
        all_labels_np = np.concatenate(all_labels, axis=0)

        metrics = self._compute_classification_metrics(all_labels_np, all_preds_np)
        metrics["loss"] = avg_loss

        # Per-HCC F1 (label-wise).
        per_hcc_f1 = self._compute_per_class_f1(all_labels_np, all_preds_np)
        metrics["per_hcc_f1"] = per_hcc_f1

        return metrics

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------
    def _save_checkpoint(
        self,
        epoch: int,
        metrics: dict[str, Any],
        is_best: bool = False,
    ) -> None:
        """Save model checkpoint and metadata.

        Parameters
        ----------
        epoch : int
        metrics : dict
        is_best : bool
            If True, also save to the ``best/`` subdirectory.
        """
        # Epoch checkpoint.
        epoch_dir = self.output_dir / f"checkpoint-epoch-{epoch}"
        self._save_model_to_dir(epoch_dir, epoch, metrics)

        if is_best:
            best_dir = self.output_dir / "best"
            self._save_model_to_dir(best_dir, epoch, metrics)
            logger.info("Saved best checkpoint to %s", best_dir)

    def _save_model_to_dir(
        self,
        directory: Path,
        epoch: int,
        metrics: dict[str, Any],
    ) -> None:
        """Persist model state, optimizer state, and metadata to *directory*."""
        directory.mkdir(parents=True, exist_ok=True)

        # Model (using HCCPredictor.save_pretrained if available).
        if hasattr(self.model, "save_pretrained"):
            self.model.save_pretrained(directory)
        else:
            torch.save(self.model.state_dict(), directory / "model_weights.pt")

        # Optimizer + scheduler state for resuming.
        torch.save(
            {
                "epoch": epoch,
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "scaler_state_dict": self.scaler.state_dict(),
                "global_step": self.global_step,
                "best_val_f1": self.best_val_f1,
                "best_epoch": self.best_epoch,
            },
            directory / "trainer_state.pt",
        )

        # Metrics snapshot.
        serialisable_metrics = _make_json_serialisable(metrics)
        with open(directory / "metrics.json", "w", encoding="utf-8") as fh:
            json.dump(
                {"epoch": epoch, "metrics": serialisable_metrics},
                fh,
                indent=2,
            )

    # ------------------------------------------------------------------
    # Early stopping
    # ------------------------------------------------------------------
    def _early_stopping_check(self, val_metric: float) -> bool:
        """Return True if training should stop."""
        return self.patience_counter >= self.config.early_stopping_patience

    # ------------------------------------------------------------------
    # Optimizer / scheduler builders
    # ------------------------------------------------------------------
    def _build_optimizer(self) -> torch.optim.Optimizer:
        """AdamW with weight-decay applied only to non-bias, non-LayerNorm
        parameters."""
        no_decay = {"bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm.weight", "layer_norm.bias"}
        param_groups = [
            {
                "params": [
                    p
                    for n, p in self.model.named_parameters()
                    if not any(nd in n for nd in no_decay) and p.requires_grad
                ],
                "weight_decay": self.config.weight_decay,
            },
            {
                "params": [
                    p
                    for n, p in self.model.named_parameters()
                    if any(nd in n for nd in no_decay) and p.requires_grad
                ],
                "weight_decay": 0.0,
            },
        ]
        return torch.optim.AdamW(param_groups, lr=self.config.learning_rate)

    def _compute_total_steps(self) -> int:
        steps_per_epoch = math.ceil(len(self.train_loader) / self.config.gradient_accumulation_steps)
        return steps_per_epoch * self.config.epochs

    def _build_scheduler(
        self,
        total_steps: int,
        warmup_steps: int,
    ) -> torch.optim.lr_scheduler.LambdaLR:
        """Linear warmup followed by cosine decay to 0."""

        def lr_lambda(current_step: int) -> float:
            if current_step < warmup_steps:
                return max(1e-8, float(current_step) / float(max(1, warmup_steps)))
            progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    @staticmethod
    def _compute_classification_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> dict[str, float]:
        """Compute micro/macro/weighted/samples-averaged F1, precision, recall.

        Parameters
        ----------
        y_true : (N, C) binary indicator matrix
        y_pred : (N, C) binary predictions

        Returns
        -------
        dict of metric name -> value
        """
        metrics: dict[str, float] = {}
        for average in ("micro", "macro", "weighted"):
            try:
                metrics[f"f1_{average}"] = float(
                    f1_score(y_true, y_pred, average=average, zero_division=0)
                )
                metrics[f"precision_{average}"] = float(
                    precision_score(y_true, y_pred, average=average, zero_division=0)
                )
                metrics[f"recall_{average}"] = float(
                    recall_score(y_true, y_pred, average=average, zero_division=0)
                )
            except Exception as exc:
                logger.warning("Metric computation failed for average=%s: %s", average, exc)
                metrics[f"f1_{average}"] = 0.0
                metrics[f"precision_{average}"] = 0.0
                metrics[f"recall_{average}"] = 0.0

        # Samples-average (each sample treated independently).
        try:
            metrics["f1_samples"] = float(
                f1_score(y_true, y_pred, average="samples", zero_division=0)
            )
        except Exception:
            metrics["f1_samples"] = 0.0

        return metrics

    def _compute_per_class_f1(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> dict[str, float]:
        """Per-class F1 scores, keyed by HCC code (or index if mapping
        unavailable).
        """
        per_class: dict[str, float] = {}
        num_labels = y_true.shape[1] if y_true.ndim == 2 else 0

        # Access label mapping from the model.
        label_mapping: dict[int, str] = {}
        if hasattr(self.model, "label_mapping"):
            label_mapping = self.model.label_mapping

        for i in range(num_labels):
            col_true = y_true[:, i]
            col_pred = y_pred[:, i]
            if col_true.sum() == 0 and col_pred.sum() == 0:
                f1 = 1.0  # Both empty -> perfect for this class.
            elif col_true.sum() == 0 or col_pred.sum() == 0:
                f1 = 0.0
            else:
                f1 = float(f1_score(col_true, col_pred, zero_division=0))
            code = label_mapping.get(i, f"label_{i}")
            per_class[code] = round(f1, 4)

        return per_class

    # ------------------------------------------------------------------
    # History persistence
    # ------------------------------------------------------------------
    def _save_training_history(self) -> None:
        history_path = self.output_dir / "training_history.json"
        serialisable = _make_json_serialisable(self.training_history)
        with open(history_path, "w", encoding="utf-8") as fh:
            json.dump(serialisable, fh, indent=2)
        logger.info("Training history saved to %s", history_path)

        # Also persist config.
        config_path = self.output_dir / "train_config.json"
        with open(config_path, "w", encoding="utf-8") as fh:
            json.dump(self.config.to_dict(), fh, indent=2)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def _make_json_serialisable(obj: Any) -> Any:
    """Recursively convert numpy/torch types to JSON-friendly Python types."""
    if isinstance(obj, dict):
        return {str(k): _make_json_serialisable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_json_serialisable(item) for item in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj
