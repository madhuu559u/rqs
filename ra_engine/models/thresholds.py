"""
Per-class and global threshold tuning for the HCC predictor.

After training, the default 0.5 sigmoid threshold is rarely optimal for
every HCC class. ThresholdTuner sweeps thresholds on a held-out validation
set and selects the per-class (or global) threshold that maximises a chosen
metric (F1 by default).

Usage:
    tuner = ThresholdTuner(model, val_dataset)
    per_class = tuner.tune_per_class(metric="f1")
    tuner.save_thresholds(per_class, "thresholds.json")

    # At inference time:
    thresholds = ThresholdTuner.load_thresholds("thresholds.json")
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import f1_score, precision_score, recall_score

logger = logging.getLogger(__name__)

# Threshold search grid: 0.10, 0.15, ..., 0.85, 0.90
_THRESHOLD_GRID = np.round(np.arange(0.10, 0.91, 0.05), 2).tolist()
_DEFAULT_THRESHOLD = 0.5


class ThresholdTuner:
    """Sweep classification thresholds on validation data to maximise a
    target metric (F1, precision, or recall) per-class or globally.

    Parameters
    ----------
    model : torch.nn.Module
        A trained HCCPredictor (or compatible model that outputs logits).
    val_dataset : Dataset
        Validation dataset returning dicts with ``input_ids``,
        ``attention_mask``, and ``labels`` keys.
    batch_size : int
        Batch size for running inference on the validation set.
    """

    SUPPORTED_METRICS = {"f1", "precision", "recall"}

    def __init__(
        self,
        model: torch.nn.Module,
        val_dataset: Dataset,
        batch_size: int = 8,
    ) -> None:
        self.model = model
        self.val_dataset = val_dataset
        self.batch_size = batch_size

        # Determine device from model parameters.
        try:
            self.device = next(model.parameters()).device
        except StopIteration:
            self.device = torch.device("cpu")

        # Cache for validation predictions (computed once).
        self._y_true: np.ndarray | None = None
        self._y_scores: np.ndarray | None = None

        # Resolve label mapping from model.
        self._label_mapping: dict[int, str] = {}
        if hasattr(model, "label_mapping"):
            self._label_mapping = model.label_mapping

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def tune_per_class(self, metric: str = "f1") -> dict[str, float]:
        """Find the optimal threshold for each HCC class independently.

        Parameters
        ----------
        metric : str
            Target metric to maximise.  One of ``"f1"``, ``"precision"``,
            ``"recall"``.

        Returns
        -------
        dict[str, float]
            Mapping from HCC code (or ``"label_<i>"``) to its optimal
            threshold. Classes where tuning doesn't beat 0.5 keep the
            default.
        """
        self._validate_metric(metric)
        y_true, y_scores = self._get_predictions()
        num_labels = y_true.shape[1]

        thresholds: dict[str, float] = {}

        for i in range(num_labels):
            col_true = y_true[:, i]
            col_scores = y_scores[:, i]
            code = self._label_mapping.get(i, f"label_{i}")

            # Skip classes with no positive or all-positive samples.
            pos_count = int(col_true.sum())
            if pos_count == 0 or pos_count == len(col_true):
                thresholds[code] = _DEFAULT_THRESHOLD
                logger.debug(
                    "Class %s — trivial distribution (pos=%d/%d), using default %.2f",
                    code,
                    pos_count,
                    len(col_true),
                    _DEFAULT_THRESHOLD,
                )
                continue

            best_thresh = _DEFAULT_THRESHOLD
            best_score = self._single_class_metric(col_true, col_scores, _DEFAULT_THRESHOLD, metric)

            for t in _THRESHOLD_GRID:
                score = self._single_class_metric(col_true, col_scores, t, metric)
                if score > best_score:
                    best_score = score
                    best_thresh = t

            thresholds[code] = round(best_thresh, 2)
            if best_thresh != _DEFAULT_THRESHOLD:
                logger.debug(
                    "Class %s — optimal threshold %.2f (%s=%.4f vs default %.4f)",
                    code,
                    best_thresh,
                    metric,
                    best_score,
                    self._single_class_metric(col_true, col_scores, _DEFAULT_THRESHOLD, metric),
                )

        logger.info(
            "Per-class threshold tuning complete: %d classes, %d adjusted from default",
            num_labels,
            sum(1 for v in thresholds.values() if v != _DEFAULT_THRESHOLD),
        )
        return thresholds

    def tune_global(self, metric: str = "f1") -> float:
        """Find a single optimal threshold applied to all classes.

        Parameters
        ----------
        metric : str
            Target metric to maximise.

        Returns
        -------
        float
            The global threshold that maximises the chosen metric
            (micro-averaged across all classes).
        """
        self._validate_metric(metric)
        y_true, y_scores = self._get_predictions()

        best_thresh = _DEFAULT_THRESHOLD
        best_score = self._global_metric(y_true, y_scores, _DEFAULT_THRESHOLD, metric)

        for t in _THRESHOLD_GRID:
            score = self._global_metric(y_true, y_scores, t, metric)
            if score > best_score:
                best_score = score
                best_thresh = t

        logger.info(
            "Global threshold tuning: optimal=%.2f (%s_micro=%.4f)",
            best_thresh,
            metric,
            best_score,
        )
        return round(best_thresh, 2)

    # ------------------------------------------------------------------
    # Compute metrics at a given threshold
    # ------------------------------------------------------------------
    @staticmethod
    def _compute_metrics_at_threshold(
        y_true: np.ndarray,
        y_scores: np.ndarray,
        threshold: float,
    ) -> dict[str, float]:
        """Compute precision, recall, and F1 at a specific threshold.

        Works for both single-class (1-D arrays) and multi-class (2-D)
        inputs.

        Parameters
        ----------
        y_true : np.ndarray
            Ground truth binary labels.
        y_scores : np.ndarray
            Predicted scores (sigmoid outputs).
        threshold : float
            Classification threshold.

        Returns
        -------
        dict with keys: f1, precision, recall (micro-averaged for multi-class).
        """
        y_pred = (y_scores >= threshold).astype(np.float32)

        if y_true.ndim == 1:
            # Single class.
            tp = float(((y_pred == 1) & (y_true == 1)).sum())
            fp = float(((y_pred == 1) & (y_true == 0)).sum())
            fn = float(((y_pred == 0) & (y_true == 1)).sum())
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
            return {"f1": f1, "precision": precision, "recall": recall}

        # Multi-class micro average.
        return {
            "f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
            "precision": float(precision_score(y_true, y_pred, average="micro", zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    @staticmethod
    def save_thresholds(
        thresholds: dict[str, float] | float,
        output_path: str | Path,
    ) -> None:
        """Save thresholds to a JSON file.

        Parameters
        ----------
        thresholds : dict[str, float] | float
            Per-class mapping **or** a single global float.
        output_path : str | Path
            Destination file path.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        payload: dict[str, Any]
        if isinstance(thresholds, (int, float)):
            payload = {"type": "global", "threshold": float(thresholds)}
        else:
            payload = {"type": "per_class", "thresholds": {str(k): float(v) for k, v in thresholds.items()}}

        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        logger.info("Thresholds saved to %s", output_path)

    @staticmethod
    def load_thresholds(path: str | Path) -> dict[str, float] | float:
        """Load thresholds from a JSON file.

        Returns
        -------
        dict[str, float] for per-class thresholds, or a float for global.

        Raises
        ------
        FileNotFoundError
            If *path* does not exist.
        ValueError
            If the JSON structure is unrecognised.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Thresholds file not found: {path}")

        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)

        kind = payload.get("type", "")
        if kind == "global":
            return float(payload["threshold"])
        if kind == "per_class":
            return {str(k): float(v) for k, v in payload["thresholds"].items()}

        # Legacy format: flat dict.
        if isinstance(payload, dict) and all(isinstance(v, (int, float)) for v in payload.values()):
            return {str(k): float(v) for k, v in payload.items()}

        raise ValueError(f"Unrecognised thresholds format in {path}")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _validate_metric(self, metric: str) -> None:
        if metric not in self.SUPPORTED_METRICS:
            raise ValueError(
                f"Unsupported metric '{metric}'. Choose from {self.SUPPORTED_METRICS}"
            )

    def _get_predictions(self) -> tuple[np.ndarray, np.ndarray]:
        """Run inference on the full validation set (cached after first call).

        Returns
        -------
        y_true : (N, C) binary labels
        y_scores : (N, C) sigmoid scores
        """
        if self._y_true is not None and self._y_scores is not None:
            return self._y_true, self._y_scores

        logger.info("Running validation inference for threshold tuning (%d samples)...", len(self.val_dataset))

        loader = DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
        )

        all_labels: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []

        self.model.eval()
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"]

                logits = self.model(input_ids, attention_mask)
                scores = torch.sigmoid(logits).cpu().numpy()

                all_labels.append(labels.numpy())
                all_scores.append(scores)

        self._y_true = np.concatenate(all_labels, axis=0)
        self._y_scores = np.concatenate(all_scores, axis=0)

        logger.info(
            "Validation inference complete — shape: %s, positive rate: %.3f",
            self._y_true.shape,
            self._y_true.mean(),
        )
        return self._y_true, self._y_scores

    @staticmethod
    def _single_class_metric(
        y_true: np.ndarray,
        y_scores: np.ndarray,
        threshold: float,
        metric: str,
    ) -> float:
        """Compute a single metric for one class at a given threshold."""
        y_pred = (y_scores >= threshold).astype(np.float32)
        tp = float(((y_pred == 1) & (y_true == 1)).sum())
        fp = float(((y_pred == 1) & (y_true == 0)).sum())
        fn = float(((y_pred == 0) & (y_true == 1)).sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        if metric == "f1":
            return (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        if metric == "precision":
            return precision
        if metric == "recall":
            return recall
        return 0.0

    @staticmethod
    def _global_metric(
        y_true: np.ndarray,
        y_scores: np.ndarray,
        threshold: float,
        metric: str,
    ) -> float:
        """Compute a micro-averaged metric across all classes at a threshold."""
        y_pred = (y_scores >= threshold).astype(np.float32)
        try:
            if metric == "f1":
                return float(f1_score(y_true, y_pred, average="micro", zero_division=0))
            if metric == "precision":
                return float(precision_score(y_true, y_pred, average="micro", zero_division=0))
            if metric == "recall":
                return float(recall_score(y_true, y_pred, average="micro", zero_division=0))
        except Exception as exc:
            logger.warning("Global metric computation failed at threshold %.2f: %s", threshold, exc)
        return 0.0
