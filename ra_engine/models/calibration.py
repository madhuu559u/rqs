"""Post-training calibration for the multi-label HCC predictor.

Fits per-label calibration models (isotonic regression or Platt scaling)
on validation set predictions.  The calibrated probabilities better reflect
true positive rates, which is critical for threshold tuning.

Usage::

    from ra_engine.models.calibration import HCCCalibrator

    calibrator = HCCCalibrator(method="isotonic")
    calibrator.fit(y_true_val, y_scores_val, label_names=label_list)
    calibrated_scores = calibrator.transform(y_scores_test)
    calibrator.save("models/ra_engine/hcc_predictor/best/calibration.json")

    # Later, load:
    calibrator = HCCCalibrator.load("models/ra_engine/hcc_predictor/best/calibration.json")

Integration with training:
    # In train_hcc.py, after training completes and val predictions are available:
    #   calibrator = HCCCalibrator(method="isotonic")
    #   calibrator.fit(val_labels, val_scores, label_names)
    #   calibrator.save(output_dir / "calibration.json")
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)

# Minimum number of positive examples required to fit a calibrator for a label.
_MIN_POSITIVES = 5

# Number of bins used when computing Expected Calibration Error.
_ECE_N_BINS = 10


class HCCCalibrator:
    """Per-label post-training probability calibration.

    Supports two methods:

    - ``"isotonic"`` — non-parametric isotonic regression via
      :class:`sklearn.isotonic.IsotonicRegression`.  Flexible and generally
      preferred when the validation set is large enough (>100 positives per
      label).
    - ``"platt"`` — parametric Platt scaling via a one-feature
      :class:`sklearn.linear_model.LogisticRegression`.  More stable with
      smaller calibration sets.

    Parameters
    ----------
    method : str
        Calibration method.  One of ``"isotonic"`` or ``"platt"``.
    """

    SUPPORTED_METHODS = {"isotonic", "platt"}

    def __init__(self, method: str = "isotonic") -> None:
        if method not in self.SUPPORTED_METHODS:
            raise ValueError(
                f"Unsupported calibration method '{method}'. "
                f"Choose from {self.SUPPORTED_METHODS}"
            )
        self.method: str = method
        self._calibrators: dict[int, Any] = {}
        self._label_names: list[str] = []
        self._fitted: bool = False
        # Cache pre/post ECE per label for diagnostics.
        self._diagnostics_cache: dict[int, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------
    def fit(
        self,
        y_true: np.ndarray,
        y_scores: np.ndarray,
        label_names: list[str] | None = None,
    ) -> "HCCCalibrator":
        """Fit per-label calibration models on validation predictions.

        Parameters
        ----------
        y_true : np.ndarray of shape (n_samples, n_labels)
            Binary ground-truth labels.
        y_scores : np.ndarray of shape (n_samples, n_labels)
            Raw sigmoid scores in [0, 1].
        label_names : list[str] | None
            Optional human-readable label names (length must match n_labels).

        Returns
        -------
        self
            For method chaining.
        """
        y_true = np.asarray(y_true, dtype=np.float64)
        y_scores = np.asarray(y_scores, dtype=np.float64)

        if y_true.ndim != 2 or y_scores.ndim != 2:
            raise ValueError(
                "y_true and y_scores must be 2-D arrays of shape (n_samples, n_labels). "
                f"Got shapes {y_true.shape} and {y_scores.shape}."
            )
        if y_true.shape != y_scores.shape:
            raise ValueError(
                f"Shape mismatch: y_true {y_true.shape} vs y_scores {y_scores.shape}."
            )

        n_samples, n_labels = y_true.shape

        if label_names is not None:
            if len(label_names) != n_labels:
                raise ValueError(
                    f"label_names length ({len(label_names)}) != n_labels ({n_labels})."
                )
            self._label_names = list(label_names)
        else:
            self._label_names = [f"label_{i}" for i in range(n_labels)]

        self._calibrators = {}
        self._diagnostics_cache = {}
        n_calibrated = 0
        n_skipped = 0

        for i in range(n_labels):
            col_true = y_true[:, i]
            col_scores = y_scores[:, i]
            n_positive = int(col_true.sum())
            label_name = self._label_names[i]

            # Compute ECE before calibration.
            ece_before = self._compute_ece(col_true, col_scores)

            # Skip labels with too few positives or degenerate distributions.
            n_negative = n_samples - n_positive
            if n_positive < _MIN_POSITIVES or n_negative < _MIN_POSITIVES:
                n_skipped += 1
                self._diagnostics_cache[i] = {
                    "n_positive": n_positive,
                    "calibrated": False,
                    "ece_before": round(ece_before, 4),
                    "ece_after": round(ece_before, 4),  # unchanged
                }
                logger.debug(
                    "Skipping label %s (index %d): only %d positives / %d negatives",
                    label_name,
                    i,
                    n_positive,
                    n_negative,
                )
                continue

            # Fit calibrator.
            try:
                if self.method == "isotonic":
                    cal = IsotonicRegression(
                        y_min=0.0, y_max=1.0, out_of_bounds="clip"
                    )
                    cal.fit(col_scores, col_true)
                else:
                    # Platt scaling: logistic regression on the raw score as
                    # the single feature.
                    cal = LogisticRegression(
                        solver="lbfgs",
                        max_iter=1000,
                        random_state=42,
                    )
                    cal.fit(col_scores.reshape(-1, 1), col_true)

                self._calibrators[i] = cal
                n_calibrated += 1

                # Compute ECE after calibration.
                calibrated_scores = self._apply_single(cal, col_scores)
                ece_after = self._compute_ece(col_true, calibrated_scores)

                self._diagnostics_cache[i] = {
                    "n_positive": n_positive,
                    "calibrated": True,
                    "ece_before": round(ece_before, 4),
                    "ece_after": round(ece_after, 4),
                }

            except Exception as exc:
                n_skipped += 1
                logger.warning(
                    "Failed to fit calibrator for label %s (index %d): %s",
                    label_name,
                    i,
                    exc,
                )
                self._diagnostics_cache[i] = {
                    "n_positive": n_positive,
                    "calibrated": False,
                    "ece_before": round(ece_before, 4),
                    "ece_after": round(ece_before, 4),
                }

        self._fitted = True

        logger.info(
            "Calibration fit complete (method=%s): %d/%d labels calibrated, %d skipped",
            self.method,
            n_calibrated,
            n_labels,
            n_skipped,
        )
        return self

    # ------------------------------------------------------------------
    # transform
    # ------------------------------------------------------------------
    def transform(self, y_scores: np.ndarray) -> np.ndarray:
        """Apply fitted calibration to raw sigmoid scores.

        Parameters
        ----------
        y_scores : np.ndarray of shape (n_samples, n_labels)
            Raw scores in [0, 1].

        Returns
        -------
        np.ndarray of shape (n_samples, n_labels)
            Calibrated scores, clamped to [0, 1].  Labels without a fitted
            calibrator pass through unchanged.
        """
        if not self._fitted:
            raise RuntimeError("HCCCalibrator has not been fit yet. Call fit() first.")

        y_scores = np.asarray(y_scores, dtype=np.float64)
        if y_scores.ndim != 2:
            raise ValueError(
                f"y_scores must be 2-D (n_samples, n_labels). Got shape {y_scores.shape}."
            )

        result = y_scores.copy()
        for i, cal in self._calibrators.items():
            if i >= y_scores.shape[1]:
                continue
            result[:, i] = self._apply_single(cal, y_scores[:, i])

        # Clamp to [0, 1].
        np.clip(result, 0.0, 1.0, out=result)
        return result

    # ------------------------------------------------------------------
    # save / load
    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        """Serialize the calibrator state to a JSON file.

        For isotonic calibrators the piecewise-linear knots
        (``X_thresholds_``, ``y_thresholds_``) are saved.  For Platt
        calibrators the logistic regression coefficients and intercept are
        saved.

        Parameters
        ----------
        path : str | Path
            Output file path (should end in ``.json``).
        """
        if not self._fitted:
            raise RuntimeError("Cannot save an unfitted HCCCalibrator.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        serialized_calibrators: dict[str, dict[str, Any]] = {}
        for label_idx, cal in self._calibrators.items():
            if self.method == "isotonic":
                # sklearn >= 1.1 uses X_thresholds_/y_thresholds_;
                # older versions used X_/y_.  Handle both.
                x_knots = getattr(cal, "X_thresholds_", None)
                if x_knots is None:
                    x_knots = getattr(cal, "X_", None)
                y_knots = getattr(cal, "y_thresholds_", None)
                if y_knots is None:
                    y_knots = getattr(cal, "y_", None)
                serialized_calibrators[str(label_idx)] = {
                    "X_thresholds_": x_knots.tolist() if x_knots is not None else [],
                    "y_thresholds_": y_knots.tolist() if y_knots is not None else [],
                }
            else:
                # Platt: LogisticRegression coefficients.
                serialized_calibrators[str(label_idx)] = {
                    "coef": cal.coef_.tolist(),
                    "intercept": cal.intercept_.tolist(),
                    "classes": cal.classes_.tolist(),
                }

        payload = {
            "method": self.method,
            "label_names": self._label_names,
            "fitted": self._fitted,
            "calibrators": serialized_calibrators,
        }

        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

        logger.info(
            "Calibrator saved to %s (%d label calibrators)", path, len(serialized_calibrators)
        )

    @classmethod
    def load(cls, path: str | Path) -> "HCCCalibrator":
        """Load a previously saved HCCCalibrator from a JSON file.

        Parameters
        ----------
        path : str | Path
            Path to the JSON file produced by :meth:`save`.

        Returns
        -------
        HCCCalibrator
            Fully reconstructed calibrator ready for :meth:`transform`.

        Raises
        ------
        FileNotFoundError
            If *path* does not exist.
        ValueError
            If the JSON structure is unrecognised or corrupt.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Calibration file not found: {path}")

        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)

        method = payload.get("method", "isotonic")
        calibrator = cls(method=method)
        calibrator._label_names = payload.get("label_names", [])
        calibrator._fitted = payload.get("fitted", True)

        raw_cals = payload.get("calibrators", {})
        for label_idx_str, params in raw_cals.items():
            label_idx = int(label_idx_str)

            if method == "isotonic":
                # Reconstruct by fitting on the saved knots directly.
                # The knots are the canonical (X, y) pairs of the piecewise
                # linear isotonic function — fitting on them reproduces the
                # exact same function.
                x_key = "X_thresholds_" if "X_thresholds_" in params else "X_"
                y_key = "y_thresholds_" if "y_thresholds_" in params else "y_"
                x_knots = np.array(params[x_key], dtype=np.float64)
                y_knots = np.array(params[y_key], dtype=np.float64)
                if len(x_knots) == 0 or len(y_knots) == 0:
                    logger.warning(
                        "Empty knots for label index %d — skipping", label_idx
                    )
                    continue
                cal = IsotonicRegression(
                    y_min=0.0, y_max=1.0, out_of_bounds="clip"
                )
                # Fit on the saved knots — this is an identity operation that
                # reconstructs the internal interpolation function exactly.
                cal.fit(x_knots, y_knots)
                calibrator._calibrators[label_idx] = cal

            else:
                # Platt: reconstruct LogisticRegression.
                cal = LogisticRegression(
                    solver="lbfgs",
                    max_iter=1000,
                    random_state=42,
                )
                cal.coef_ = np.array(params["coef"], dtype=np.float64)
                cal.intercept_ = np.array(params["intercept"], dtype=np.float64)
                cal.classes_ = np.array(params["classes"], dtype=np.float64)
                calibrator._calibrators[label_idx] = cal

        logger.info(
            "Calibrator loaded from %s (method=%s, %d labels)",
            path,
            method,
            len(calibrator._calibrators),
        )
        return calibrator

    # ------------------------------------------------------------------
    # get_diagnostics
    # ------------------------------------------------------------------
    def get_diagnostics(self) -> dict[str, Any]:
        """Return per-label calibration diagnostics.

        Returns
        -------
        dict
            Summary including method, counts, and per-label ECE before/after
            calibration.

        Raises
        ------
        RuntimeError
            If the calibrator has not been fit yet.
        """
        if not self._fitted:
            raise RuntimeError(
                "Diagnostics are unavailable — HCCCalibrator has not been fit."
            )

        n_labels = len(self._label_names)
        n_calibrated = len(self._calibrators)
        n_skipped = n_labels - n_calibrated

        per_label: dict[str, dict[str, Any]] = {}
        for i in range(n_labels):
            label_name = self._label_names[i]
            if i in self._diagnostics_cache:
                per_label[label_name] = self._diagnostics_cache[i]
            else:
                per_label[label_name] = {
                    "n_positive": 0,
                    "calibrated": i in self._calibrators,
                    "ece_before": None,
                    "ece_after": None,
                }

        return {
            "method": self.method,
            "n_labels": n_labels,
            "n_calibrated": n_calibrated,
            "n_skipped": n_skipped,
            "per_label": per_label,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _apply_single(
        self, cal: Any, scores: np.ndarray
    ) -> np.ndarray:
        """Apply a single fitted calibrator to a 1-D array of scores.

        Parameters
        ----------
        cal : IsotonicRegression or LogisticRegression
            A fitted calibration model.
        scores : np.ndarray of shape (n_samples,)
            Raw scores for one label.

        Returns
        -------
        np.ndarray of shape (n_samples,)
            Calibrated scores.
        """
        if self.method == "isotonic":
            return cal.transform(scores)
        else:
            # Platt: predict_proba returns [[P(class=0), P(class=1)], ...].
            probs = cal.predict_proba(scores.reshape(-1, 1))
            # Return P(class=1).  If the classifier only saw one class during
            # fit (edge case), predict_proba may have only one column.
            if probs.shape[1] == 2:
                return probs[:, 1]
            return probs[:, 0]

    @staticmethod
    def _compute_ece(
        y_true: np.ndarray,
        y_prob: np.ndarray,
        n_bins: int = _ECE_N_BINS,
    ) -> float:
        """Compute Expected Calibration Error.

        Uses :func:`sklearn.calibration.calibration_curve` to bin predicted
        probabilities and measure the average absolute gap between predicted
        and true frequencies.

        Parameters
        ----------
        y_true : np.ndarray of shape (n_samples,)
            Binary ground truth.
        y_prob : np.ndarray of shape (n_samples,)
            Predicted probabilities in [0, 1].
        n_bins : int
            Number of bins.

        Returns
        -------
        float
            The ECE value (lower is better).
        """
        y_true = np.asarray(y_true).ravel()
        y_prob = np.asarray(y_prob).ravel()

        if len(y_true) == 0:
            return 0.0

        # calibration_curve may raise if there are too few samples per bin.
        try:
            fraction_of_positives, mean_predicted_value = calibration_curve(
                y_true, y_prob, n_bins=n_bins, strategy="uniform"
            )
        except ValueError:
            return 0.0

        # Weight each bin by the fraction of samples that fall in it.
        # calibration_curve doesn't return bin counts, so we compute them.
        bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
        bin_indices = np.digitize(y_prob, bin_edges[1:-1])  # 0-indexed bins
        bin_counts = np.bincount(bin_indices, minlength=n_bins)
        # Only keep bins that calibration_curve actually returned (non-empty bins).
        non_empty_mask = bin_counts > 0
        non_empty_counts = bin_counts[non_empty_mask]

        # The number of bins returned by calibration_curve may differ from
        # the number of non-empty bins we computed (due to implementation
        # details).  Align by using the shorter length.
        n_returned = len(fraction_of_positives)
        if n_returned != len(non_empty_counts):
            # Fallback: simple unweighted mean of per-bin gaps.
            ece = float(
                np.mean(np.abs(fraction_of_positives - mean_predicted_value))
            )
            return ece

        total_in_bins = non_empty_counts.sum()
        if total_in_bins == 0:
            return 0.0

        weights = non_empty_counts / total_in_bins
        per_bin_error = np.abs(fraction_of_positives - mean_predicted_value)
        ece = float(np.dot(weights, per_bin_error))
        return ece
