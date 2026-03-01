"""RAF-weighted evaluation metrics for the RA Engine.

Provides standard classification metrics (micro/macro F1, recall@k) plus
domain-specific metrics that weight HCC predictions by their financial
and audit impact:

    - **RAF-weighted recall** -- each HCC's recall is weighted by its
      CMS coefficient, so missing a high-value HCC hurts more.
    - **Audit-weighted precision** -- false positives on high-audit-risk
      HCCs are penalized more heavily.
    - **Evidence validity rate** -- fraction of predicted ICD codes with
      non-empty, valid evidence spans.
    - **Hierarchy violation rate** -- should be ~0 if hierarchy
      suppression works correctly.

Usage::

    from ra_engine.scoring.metrics import (
        compute_raf_weighted_recall,
        compute_all_metrics,
    )
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Optional

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

logger = logging.getLogger(__name__)


# ── Standard classification metrics ──────────────────────────────────


def compute_micro_f1(
    y_true: list[list[int]] | np.ndarray,
    y_pred: list[list[int]] | np.ndarray,
) -> float:
    """Compute micro-averaged F1 across all labels.

    Parameters
    ----------
    y_true : array-like of shape (n_samples, n_labels)
        Binary ground-truth label matrix.
    y_pred : array-like of shape (n_samples, n_labels)
        Binary predicted label matrix.

    Returns
    -------
    float
        Micro-averaged F1 score in [0, 1].
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    if y_true_arr.size == 0 or y_pred_arr.size == 0:
        return 0.0

    return float(f1_score(y_true_arr, y_pred_arr, average="micro", zero_division=0))


def compute_macro_f1(
    y_true: list[list[int]] | np.ndarray,
    y_pred: list[list[int]] | np.ndarray,
) -> float:
    """Compute macro-averaged F1 across all labels.

    Parameters
    ----------
    y_true : array-like of shape (n_samples, n_labels)
        Binary ground-truth label matrix.
    y_pred : array-like of shape (n_samples, n_labels)
        Binary predicted label matrix.

    Returns
    -------
    float
        Macro-averaged F1 score in [0, 1].
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    if y_true_arr.size == 0 or y_pred_arr.size == 0:
        return 0.0

    return float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))


def compute_recall_at_k(
    y_true: list[list[int]] | np.ndarray,
    y_scores: list[list[float]] | np.ndarray,
    k: int,
) -> float:
    """Compute recall@k: fraction of true positives in the top-k predictions.

    For each sample, the top-k labels by predicted score are selected,
    and recall is computed as the fraction of actual positives captured.

    Parameters
    ----------
    y_true : array-like of shape (n_samples, n_labels)
        Binary ground-truth label matrix.
    y_scores : array-like of shape (n_samples, n_labels)
        Continuous prediction scores (higher = more confident).
    k : int
        Number of top predictions to consider per sample.

    Returns
    -------
    float
        Average recall@k across all samples.
    """
    y_true_arr = np.asarray(y_true)
    y_scores_arr = np.asarray(y_scores)

    if y_true_arr.size == 0 or y_scores_arr.size == 0:
        return 0.0

    n_samples = y_true_arr.shape[0]
    if n_samples == 0:
        return 0.0

    recalls = []
    for i in range(n_samples):
        true_labels = y_true_arr[i]
        scores = y_scores_arr[i]

        n_true = int(true_labels.sum())
        if n_true == 0:
            # No positives to recall -- skip this sample
            continue

        # Select top-k indices by score
        top_k_indices = np.argsort(scores)[-k:]
        predicted_at_k = np.zeros_like(true_labels)
        predicted_at_k[top_k_indices] = 1

        # Recall = true positives in top-k / total true positives
        tp_at_k = int((true_labels * predicted_at_k).sum())
        recalls.append(tp_at_k / n_true)

    if not recalls:
        return 0.0

    return float(np.mean(recalls))


# ── Domain-specific RAF/audit metrics ────────────────────────────────


def compute_raf_weighted_recall(
    y_true_hccs: list[set[str]],
    y_pred_hccs: list[set[str]],
    coefficients: dict[str, float],
) -> float:
    """Compute RAF-weighted recall across a set of examples.

    Each HCC's recall contribution is weighted by its CMS coefficient.
    This is the **primary evaluation metric** for risk adjustment coding:
    missing a high-value HCC (e.g., HCC17 at 4.209) costs more than
    missing a low-value one (e.g., HCC23 at 0.186).

    Parameters
    ----------
    y_true_hccs : list[set[str]]
        Ground-truth HCC codes per example (e.g., ``[{"HCC37", "HCC226"}]``).
    y_pred_hccs : list[set[str]]
        Predicted HCC codes per example.
    coefficients : dict[str, float]
        Mapping of HCC code -> RAF coefficient (e.g., ``{"HCC37": 0.166}``).

    Returns
    -------
    float
        RAF-weighted recall in [0, 1].  Higher is better.
    """
    if not y_true_hccs:
        return 0.0

    # Accumulate per-HCC stats across all examples
    hcc_true_count: dict[str, int] = defaultdict(int)
    hcc_tp_count: dict[str, int] = defaultdict(int)

    for true_set, pred_set in zip(y_true_hccs, y_pred_hccs):
        norm_true = {_normalize_hcc(h) for h in true_set}
        norm_pred = {_normalize_hcc(h) for h in pred_set}

        for hcc in norm_true:
            hcc_true_count[hcc] += 1
            if hcc in norm_pred:
                hcc_tp_count[hcc] += 1

    # Compute weighted recall
    weighted_tp = 0.0
    weighted_total = 0.0

    for hcc, count in hcc_true_count.items():
        coeff = coefficients.get(hcc, 0.0)
        if coeff == 0.0:
            # Fall back: treat unknown coefficients as 1.0 to avoid
            # silently ignoring them.
            coeff = 1.0
            logger.debug(
                "No coefficient for %s; using 1.0 in weighted recall.", hcc
            )

        tp = hcc_tp_count.get(hcc, 0)
        weighted_tp += tp * coeff
        weighted_total += count * coeff

    if weighted_total == 0.0:
        return 0.0

    return round(weighted_tp / weighted_total, 4)


def compute_audit_weighted_precision(
    y_pred_hccs: list[set[str]],
    audit_risks: dict[str, str],
    y_true_hccs: list[set[str]],
) -> float:
    """Compute audit-weighted precision.

    False positives on high-audit-risk HCCs are penalized more heavily.
    The weight scheme is: high=3.0, medium=2.0, low=1.0.

    Parameters
    ----------
    y_pred_hccs : list[set[str]]
        Predicted HCC codes per example.
    audit_risks : dict[str, str]
        Mapping of HCC code -> audit risk level (``"low"``/``"medium"``/``"high"``).
    y_true_hccs : list[set[str]]
        Ground-truth HCC codes per example.

    Returns
    -------
    float
        Audit-weighted precision in [0, 1].  Higher is better.
    """
    risk_weights = {"high": 3.0, "medium": 2.0, "low": 1.0}

    weighted_tp = 0.0
    weighted_pred = 0.0

    for pred_set, true_set in zip(y_pred_hccs, y_true_hccs):
        norm_pred = {_normalize_hcc(h) for h in pred_set}
        norm_true = {_normalize_hcc(h) for h in true_set}

        for hcc in norm_pred:
            risk_level = audit_risks.get(hcc, "medium")
            weight = risk_weights.get(risk_level, 2.0)
            weighted_pred += weight

            if hcc in norm_true:
                weighted_tp += weight

    if weighted_pred == 0.0:
        return 0.0

    return round(weighted_tp / weighted_pred, 4)


def compute_evidence_validity_rate(predicted_icds: list[dict]) -> float:
    """Compute the fraction of predicted ICDs with valid evidence spans.

    An ICD prediction is considered to have valid evidence if it has at
    least one non-empty evidence span with a non-empty ``text`` field.

    Parameters
    ----------
    predicted_icds : list[dict]
        Each dict should have an ``"evidence_spans"`` key containing
        a list of span dicts, each with at least a ``"text"`` field.
        This aligns with the ``SupportedICD10`` schema.

    Returns
    -------
    float
        Evidence validity rate in [0, 1].
    """
    if not predicted_icds:
        return 0.0

    valid_count = 0
    for icd_entry in predicted_icds:
        spans = icd_entry.get("evidence_spans", [])
        if not spans:
            continue

        # At least one span must have non-empty text
        has_valid_span = any(
            isinstance(span, dict) and span.get("text", "").strip()
            for span in spans
        )
        if has_valid_span:
            valid_count += 1

    return round(valid_count / len(predicted_icds), 4)


def compute_hierarchy_violation_rate(
    predicted_hccs: list[set[str]],
    hierarchy_groups: dict[str, list[str]],
) -> float:
    """Compute the rate of hierarchy violations in predicted HCC sets.

    A violation occurs when a predicted set contains two HCCs from the
    same hierarchy group where the lower-ranked one should have been
    suppressed by the higher-ranked one.  This should be ~0 if hierarchy
    suppression is working correctly.

    Parameters
    ----------
    predicted_hccs : list[set[str]]
        Predicted HCC codes per example (post-suppression).
    hierarchy_groups : dict[str, list[str]]
        Mapping of group name -> ordered list of HCC codes (highest
        rank first).  E.g., ``{"Diabetes": ["HCC35", "HCC36", "HCC37", "HCC38"]}``.

    Returns
    -------
    float
        Hierarchy violation rate in [0, 1].  Should be ~0.
    """
    if not predicted_hccs:
        return 0.0

    total_examples = len(predicted_hccs)
    violated_examples = 0

    for pred_set in predicted_hccs:
        norm_pred = {_normalize_hcc(h) for h in pred_set}
        has_violation = False

        for group_name, ordered_hccs in hierarchy_groups.items():
            norm_ordered = [_normalize_hcc(h) for h in ordered_hccs]
            # Find which HCCs from this group are present
            present_indices = [
                i for i, hcc in enumerate(norm_ordered)
                if hcc in norm_pred
            ]

            if len(present_indices) > 1:
                # More than one HCC from the same group means the
                # lower-ranked ones should have been suppressed.
                has_violation = True
                highest_idx = present_indices[0]
                violating = [
                    norm_ordered[i] for i in present_indices[1:]
                ]
                logger.debug(
                    "Hierarchy violation in group %s: %s should suppress %s",
                    group_name,
                    norm_ordered[highest_idx],
                    violating,
                )
                break

        if has_violation:
            violated_examples += 1

    return round(violated_examples / total_examples, 4)


# ── Comprehensive metrics aggregation ────────────────────────────────


def compute_all_metrics(results: list[dict]) -> dict:
    """Compute comprehensive metrics from a list of evaluation results.

    Each result dict is expected to have:
        - ``"true_hccs"``: set or list of ground-truth HCC codes
        - ``"pred_hccs"``: set or list of predicted HCC codes
        - ``"true_icds"``: set or list of ground-truth ICD codes (optional)
        - ``"pred_icds"``: list of dicts with ``"evidence_spans"`` (optional)
        - ``"coefficients"``: dict of HCC -> float (optional, shared)
        - ``"audit_risks"``: dict of HCC -> risk level (optional)
        - ``"hierarchy_groups"``: dict of group -> ordered HCCs (optional)

    Parameters
    ----------
    results : list[dict]
        Per-example evaluation results.

    Returns
    -------
    dict
        Comprehensive metrics dictionary with keys:
        ``micro_f1``, ``macro_f1``, ``raf_weighted_recall``,
        ``audit_weighted_precision``, ``evidence_validity_rate``,
        ``hierarchy_violation_rate``, ``hcc_precision``, ``hcc_recall``,
        ``num_examples``, ``total_true_hccs``, ``total_pred_hccs``.
    """
    if not results:
        return {
            "micro_f1": 0.0,
            "macro_f1": 0.0,
            "raf_weighted_recall": 0.0,
            "audit_weighted_precision": 0.0,
            "evidence_validity_rate": 0.0,
            "hierarchy_violation_rate": 0.0,
            "hcc_precision": 0.0,
            "hcc_recall": 0.0,
            "num_examples": 0,
            "total_true_hccs": 0,
            "total_pred_hccs": 0,
        }

    # Extract shared config from first result (or defaults)
    first = results[0]
    coefficients = first.get("coefficients", {})
    audit_risks = first.get("audit_risks", {})
    hierarchy_groups = first.get("hierarchy_groups", {})

    # Collect per-example HCC sets
    y_true_hccs: list[set[str]] = []
    y_pred_hccs: list[set[str]] = []
    all_pred_icds: list[dict] = []

    all_hccs: set[str] = set()
    for r in results:
        true_set = set(r.get("true_hccs", []))
        pred_set = set(r.get("pred_hccs", []))
        y_true_hccs.append(true_set)
        y_pred_hccs.append(pred_set)
        all_hccs.update(true_set)
        all_hccs.update(pred_set)

        # Collect ICD predictions for evidence validity
        pred_icds = r.get("pred_icds", [])
        if pred_icds:
            all_pred_icds.extend(pred_icds)

    # Build binary label matrices for sklearn metrics
    hcc_list = sorted(all_hccs)
    hcc_to_idx = {hcc: i for i, hcc in enumerate(hcc_list)}
    n_labels = len(hcc_list)

    if n_labels > 0:
        y_true_matrix = np.zeros((len(results), n_labels), dtype=int)
        y_pred_matrix = np.zeros((len(results), n_labels), dtype=int)

        for i, (true_set, pred_set) in enumerate(
            zip(y_true_hccs, y_pred_hccs)
        ):
            for hcc in true_set:
                if hcc in hcc_to_idx:
                    y_true_matrix[i, hcc_to_idx[hcc]] = 1
            for hcc in pred_set:
                if hcc in hcc_to_idx:
                    y_pred_matrix[i, hcc_to_idx[hcc]] = 1

        micro_f1 = compute_micro_f1(y_true_matrix, y_pred_matrix)
        macro_f1 = compute_macro_f1(y_true_matrix, y_pred_matrix)
    else:
        micro_f1 = 0.0
        macro_f1 = 0.0

    # Set-level precision and recall
    total_tp = 0
    total_true = 0
    total_pred = 0
    for true_set, pred_set in zip(y_true_hccs, y_pred_hccs):
        norm_true = {_normalize_hcc(h) for h in true_set}
        norm_pred = {_normalize_hcc(h) for h in pred_set}
        total_tp += len(norm_true & norm_pred)
        total_true += len(norm_true)
        total_pred += len(norm_pred)

    hcc_precision = total_tp / total_pred if total_pred > 0 else 0.0
    hcc_recall = total_tp / total_true if total_true > 0 else 0.0

    # RAF-weighted recall
    raf_recall = compute_raf_weighted_recall(
        y_true_hccs, y_pred_hccs, coefficients
    )

    # Audit-weighted precision
    audit_precision = compute_audit_weighted_precision(
        y_pred_hccs, audit_risks, y_true_hccs
    )

    # Evidence validity rate
    evidence_rate = (
        compute_evidence_validity_rate(all_pred_icds)
        if all_pred_icds
        else 0.0
    )

    # Hierarchy violation rate
    hierarchy_rate = (
        compute_hierarchy_violation_rate(y_pred_hccs, hierarchy_groups)
        if hierarchy_groups
        else 0.0
    )

    return {
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "raf_weighted_recall": raf_recall,
        "audit_weighted_precision": audit_precision,
        "evidence_validity_rate": evidence_rate,
        "hierarchy_violation_rate": hierarchy_rate,
        "hcc_precision": round(hcc_precision, 4),
        "hcc_recall": round(hcc_recall, 4),
        "num_examples": len(results),
        "total_true_hccs": total_true,
        "total_pred_hccs": total_pred,
    }


# ── Helpers ──────────────────────────────────────────────────────────


def _normalize_hcc(hcc: str) -> str:
    """Normalize an HCC code to uppercase ``HCCnnn`` form."""
    hcc = hcc.strip().upper()
    if not hcc.startswith("HCC"):
        hcc = f"HCC{hcc}"
    return hcc
