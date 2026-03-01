"""Evaluation runner for RA Engine on MIMIC val/test datasets.

Loads a JSONL dataset, runs each example through an analysis function,
compares predictions against ground truth, computes comprehensive
metrics, and writes a JSON report (with optional HTML summary).

Usage::

    from ra_engine.eval.runner import EvalRunner
    from ra_engine.scoring.metrics import compute_all_metrics

    def my_analyze(text: str) -> dict:
        # ... your pipeline here ...
        return {"pred_hccs": [...], "pred_icds": [...]}

    runner = EvalRunner(
        analyze_fn=my_analyze,
        output_dir="eval_output",
    )
    report = runner.run("data/mimic/test.jsonl", split="test")
    print(f"RAF-weighted recall: {report.metrics['raf_weighted_recall']}")
"""

from __future__ import annotations

import csv
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from ra_engine.scoring.metrics import compute_all_metrics

logger = logging.getLogger(__name__)


# ── Data classes ─────────────────────────────────────────────────────


@dataclass
class EvalReport:
    """Complete evaluation report.

    Parameters
    ----------
    dataset : str
        Name or path of the evaluated dataset.
    split : str
        Dataset split (e.g., ``"test"``, ``"val"``).
    num_examples : int
        Total number of examples evaluated.
    metrics : dict
        Aggregated metrics from ``compute_all_metrics``.
    per_example_results : list[dict]
        Detailed per-example comparison results.
    timestamp : str
        ISO-8601 timestamp of when the evaluation completed.
    duration_seconds : float
        Total wall-clock time for the evaluation run.
    errors : list[dict]
        Any errors encountered during evaluation.
    """

    dataset: str = ""
    split: str = ""
    num_examples: int = 0
    metrics: dict = field(default_factory=dict)
    per_example_results: list[dict] = field(default_factory=list)
    timestamp: str = ""
    duration_seconds: float = 0.0
    errors: list[dict] = field(default_factory=list)


# ── Evaluation runner ────────────────────────────────────────────────


class EvalRunner:
    """Run evaluation of the RA Engine pipeline against a labeled dataset.

    Parameters
    ----------
    analyze_fn : Callable[[str], dict]
        A function that takes clinical note text and returns a dict
        with at least ``"pred_hccs"`` (list of predicted HCC codes)
        and optionally ``"pred_icds"`` (list of ICD prediction dicts
        with ``"evidence_spans"``).
    metrics_calculator : Callable | None
        Optional custom metrics function.  If ``None``, uses the
        default ``compute_all_metrics``.
    output_dir : str | Path
        Directory for saving evaluation reports.
    coefficients : dict[str, float] | None
        Optional HCC coefficient dict for RAF-weighted metrics.
    hierarchy_groups : dict[str, list[str]] | None
        Optional hierarchy group dict for violation rate metrics.
    """

    def __init__(
        self,
        analyze_fn: Callable[[str], dict],
        metrics_calculator: Optional[Callable] = None,
        output_dir: str | Path = "eval_output",
        coefficients: Optional[dict[str, float]] = None,
        hierarchy_groups: Optional[dict[str, list[str]]] = None,
    ) -> None:
        self._analyze_fn = analyze_fn
        self._metrics_fn = metrics_calculator or compute_all_metrics
        self._output_dir = Path(output_dir)
        self._coefficients = coefficients or {}
        self._hierarchy_groups = hierarchy_groups or {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        dataset_path: str | Path,
        split: str = "test",
    ) -> EvalReport:
        """Run evaluation on a JSONL dataset.

        Each line in the JSONL file should be a JSON object with:
            - ``"text"`` or ``"note_text"``: the clinical note
            - ``"ground_truth_hccs"``: list of ground-truth HCC codes
            - ``"ground_truth_icds"``: list of ground-truth ICD codes (optional)

        Parameters
        ----------
        dataset_path : str | Path
            Path to the JSONL dataset file.
        split : str
            Dataset split name (e.g., ``"test"``, ``"val"``).

        Returns
        -------
        EvalReport
            The completed evaluation report.
        """
        dataset_path = Path(dataset_path)
        logger.info(
            "Starting evaluation on %s (split=%s)", dataset_path.name, split
        )

        # Load dataset
        examples = self._load_dataset(dataset_path)
        if not examples:
            logger.warning("No examples loaded from %s", dataset_path)
            return EvalReport(
                dataset=str(dataset_path),
                split=split,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )

        logger.info("Loaded %d examples from %s", len(examples), dataset_path.name)

        # Process each example
        start_time = time.monotonic()
        comparisons: list[dict] = []
        errors: list[dict] = []

        for idx, example in enumerate(examples):
            try:
                note_text = example.get("text") or example.get("note_text", "")
                if not note_text:
                    logger.warning(
                        "Example %d has no text; skipping.", idx
                    )
                    errors.append({
                        "index": idx,
                        "error": "Missing note text",
                    })
                    continue

                # Run the analysis function
                prediction = self._analyze_fn(note_text)

                # Compare against ground truth
                comparison = self._compare_single(
                    prediction=prediction,
                    ground_truth=example,
                    index=idx,
                )
                comparisons.append(comparison)

                if (idx + 1) % 50 == 0:
                    logger.info(
                        "Processed %d / %d examples...",
                        idx + 1,
                        len(examples),
                    )

            except Exception as exc:
                logger.error(
                    "Error processing example %d: %s", idx, exc, exc_info=True
                )
                errors.append({
                    "index": idx,
                    "error": str(exc),
                    "type": type(exc).__name__,
                })

        elapsed = time.monotonic() - start_time

        # Aggregate metrics
        metrics = self._aggregate_metrics(comparisons)

        # Write business-first reports
        try:
            self._output_dir.mkdir(parents=True, exist_ok=True)
            self._write_errors_by_raf(comparisons, self._output_dir)
            self._write_fp_by_audit_risk(comparisons, self._output_dir)
            self._write_confusion_by_hcc(comparisons, self._output_dir)
            self._write_llm_stats(comparisons, self._output_dir)
        except Exception as e:
            logger.warning("Failed to write business reports: %s", e)

        # Build report
        report = EvalReport(
            dataset=str(dataset_path),
            split=split,
            num_examples=len(comparisons),
            metrics=metrics,
            per_example_results=comparisons,
            timestamp=datetime.now(timezone.utc).isoformat(),
            duration_seconds=round(elapsed, 2),
            errors=errors,
        )

        # Save report
        self._output_dir.mkdir(parents=True, exist_ok=True)
        report_filename = (
            f"eval_{dataset_path.stem}_{split}_"
            f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
        )
        report_path = self._output_dir / report_filename
        self.save_report(report, report_path)

        logger.info(
            "Evaluation complete: %d examples, %.1fs elapsed. "
            "Report saved to %s",
            report.num_examples,
            elapsed,
            report_path,
        )

        return report

    # ------------------------------------------------------------------
    # Single-example comparison
    # ------------------------------------------------------------------

    def _compare_single(
        self,
        prediction: dict,
        ground_truth: dict,
        index: int = 0,
    ) -> dict:
        """Compare a single prediction against ground truth.

        Parameters
        ----------
        prediction : dict
            Output from the analyze function, with at least
            ``"pred_hccs"`` key.
        ground_truth : dict
            Ground-truth record with ``"ground_truth_hccs"`` and
            optionally ``"ground_truth_icds"``.
        index : int
            Example index for logging.

        Returns
        -------
        dict
            Comparison result with keys: ``true_hccs``, ``pred_hccs``,
            ``true_icds``, ``pred_icds``, ``tp_hccs``, ``fp_hccs``,
            ``fn_hccs``, ``coefficients``, ``hierarchy_groups``.
        """
        # Extract ground truth
        true_hccs = set(
            self._normalize_hcc(h)
            for h in ground_truth.get("ground_truth_hccs", [])
        )
        true_icds = set(ground_truth.get("ground_truth_icds", []))

        # Extract predictions
        pred_hccs_raw = prediction.get("pred_hccs", [])
        pred_hccs = set(self._normalize_hcc(h) for h in pred_hccs_raw)
        pred_icds = prediction.get("pred_icds", [])

        # Set-based comparison
        tp_hccs = true_hccs & pred_hccs
        fp_hccs = pred_hccs - true_hccs
        fn_hccs = true_hccs - pred_hccs

        # Compute per-example RAF impact
        tp_raf = sum(self._coefficients.get(h, 0.0) for h in tp_hccs)
        fp_raf = sum(self._coefficients.get(h, 0.0) for h in fp_hccs)
        fn_raf = sum(self._coefficients.get(h, 0.0) for h in fn_hccs)

        return {
            "index": index,
            "true_hccs": sorted(true_hccs),
            "pred_hccs": sorted(pred_hccs),
            "true_icds": sorted(true_icds),
            "pred_icds": pred_icds,
            "tp_hccs": sorted(tp_hccs),
            "fp_hccs": sorted(fp_hccs),
            "fn_hccs": sorted(fn_hccs),
            "tp_count": len(tp_hccs),
            "fp_count": len(fp_hccs),
            "fn_count": len(fn_hccs),
            "tp_raf": round(tp_raf, 4),
            "fp_raf": round(fp_raf, 4),
            "fn_raf": round(fn_raf, 4),
            "coefficients": self._coefficients,
            "hierarchy_groups": self._hierarchy_groups,
        }

    # ------------------------------------------------------------------
    # Metrics aggregation
    # ------------------------------------------------------------------

    def _aggregate_metrics(self, comparisons: list[dict]) -> dict:
        """Aggregate per-example comparisons into summary metrics.

        Parameters
        ----------
        comparisons : list[dict]
            Per-example comparison dicts from ``_compare_single``.

        Returns
        -------
        dict
            Comprehensive aggregated metrics.
        """
        if not comparisons:
            return compute_all_metrics([])

        # Use the comprehensive metrics function
        metrics = self._metrics_fn(comparisons)

        # Add summary statistics
        total_tp = sum(c["tp_count"] for c in comparisons)
        total_fp = sum(c["fp_count"] for c in comparisons)
        total_fn = sum(c["fn_count"] for c in comparisons)
        total_tp_raf = sum(c["tp_raf"] for c in comparisons)
        total_fp_raf = sum(c["fp_raf"] for c in comparisons)
        total_fn_raf = sum(c["fn_raf"] for c in comparisons)

        metrics.update({
            "total_tp": total_tp,
            "total_fp": total_fp,
            "total_fn": total_fn,
            "total_tp_raf": round(total_tp_raf, 4),
            "total_fp_raf": round(total_fp_raf, 4),
            "total_fn_raf": round(total_fn_raf, 4),
            "avg_tp_per_example": round(total_tp / len(comparisons), 2),
            "avg_fp_per_example": round(total_fp / len(comparisons), 2),
            "avg_fn_per_example": round(total_fn / len(comparisons), 2),
        })

        # Per-HCC error analysis
        hcc_tp_counts: dict[str, int] = {}
        hcc_fp_counts: dict[str, int] = {}
        hcc_fn_counts: dict[str, int] = {}

        for c in comparisons:
            for h in c["tp_hccs"]:
                hcc_tp_counts[h] = hcc_tp_counts.get(h, 0) + 1
            for h in c["fp_hccs"]:
                hcc_fp_counts[h] = hcc_fp_counts.get(h, 0) + 1
            for h in c["fn_hccs"]:
                hcc_fn_counts[h] = hcc_fn_counts.get(h, 0) + 1

        # Top missed HCCs (by count)
        top_missed = sorted(
            hcc_fn_counts.items(), key=lambda x: x[1], reverse=True
        )[:20]
        # Top false positives (by count)
        top_fp = sorted(
            hcc_fp_counts.items(), key=lambda x: x[1], reverse=True
        )[:20]

        metrics["top_missed_hccs"] = [
            {"hcc": h, "count": c, "coefficient": self._coefficients.get(h, 0.0)}
            for h, c in top_missed
        ]
        metrics["top_false_positive_hccs"] = [
            {"hcc": h, "count": c, "coefficient": self._coefficients.get(h, 0.0)}
            for h, c in top_fp
        ]

        return metrics

    # ------------------------------------------------------------------
    # Dataset loading
    # ------------------------------------------------------------------

    def _load_dataset(self, path: Path) -> list[dict]:
        """Load a JSONL dataset file.

        Parameters
        ----------
        path : Path
            Path to the JSONL file.  Each line is a JSON object.

        Returns
        -------
        list[dict]
            Parsed examples.
        """
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        examples: list[dict] = []
        with open(path, encoding="utf-8") as fh:
            for line_num, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    example = json.loads(line)
                    examples.append(example)
                except json.JSONDecodeError as exc:
                    logger.warning(
                        "Skipping invalid JSON on line %d of %s: %s",
                        line_num,
                        path.name,
                        exc,
                    )

        return examples

    # ------------------------------------------------------------------
    # Report saving
    # ------------------------------------------------------------------

    def save_report(
        self,
        report: EvalReport,
        output_path: str | Path,
    ) -> None:
        """Save an evaluation report to JSON.

        Parameters
        ----------
        report : EvalReport
            The evaluation report to save.
        output_path : str | Path
            Destination file path.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert to a serializable dict
        report_dict = asdict(report)

        # Strip large per-example data to keep the JSON manageable.
        # Keep the full data in a separate companion file if large.
        summary_dict = dict(report_dict)
        n_examples = len(summary_dict.get("per_example_results", []))

        if n_examples > 500:
            # For very large reports, save per-example results separately
            detail_path = output_path.with_suffix(".details.json")
            with open(detail_path, "w", encoding="utf-8") as fh:
                json.dump(
                    summary_dict["per_example_results"],
                    fh,
                    indent=2,
                    default=_json_serializer,
                )
            logger.info(
                "Per-example details saved to %s (%d examples)",
                detail_path,
                n_examples,
            )
            # Replace in main report with a pointer
            summary_dict["per_example_results"] = f"See {detail_path.name}"

        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(
                summary_dict,
                fh,
                indent=2,
                default=_json_serializer,
            )

        logger.info("Evaluation report saved to %s", output_path)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_hcc(hcc: str) -> str:
        """Normalize HCC code to uppercase ``HCCnnn`` form."""
        hcc = hcc.strip().upper()
        if not hcc.startswith("HCC"):
            hcc = f"HCC{hcc}"
        return hcc

    # ------------------------------------------------------------------
    # Business-first report writers
    # ------------------------------------------------------------------

    def _write_errors_by_raf(
        self, comparisons: list[dict], output_dir: Path
    ) -> None:
        """Write errors_by_raf.csv sorted by coefficient impact.

        Lists every false-negative (missed) HCC sorted by total RAF
        impact descending so the highest-dollar misses appear first.
        """
        # Aggregate FN counts and example indices per HCC
        fn_agg: dict[str, dict] = {}
        for c in comparisons:
            for h in c["fn_hccs"]:
                if h not in fn_agg:
                    fn_agg[h] = {"fn_count": 0, "indices": []}
                fn_agg[h]["fn_count"] += 1
                fn_agg[h]["indices"].append(str(c["index"]))

        if not fn_agg:
            logger.info("No false negatives found; skipping errors_by_raf.csv")
            return

        # Build rows with coefficient lookup
        rows: list[dict] = []
        for hcc, info in fn_agg.items():
            coeff = self._coefficients.get(hcc, 0.0)
            fn_count = info["fn_count"]
            total_raf_missed = round(coeff * fn_count, 4)
            avg_raf = round(coeff, 4)
            rows.append({
                "hcc": hcc,
                "fn_count": fn_count,
                "coefficient": coeff,
                "total_raf_missed": total_raf_missed,
                "avg_raf_per_miss": avg_raf,
                "example_indices": ";".join(info["indices"]),
            })

        # Sort by total_raf_missed descending
        rows.sort(key=lambda r: r["total_raf_missed"], reverse=True)

        out_path = output_dir / "errors_by_raf.csv"
        fieldnames = [
            "hcc",
            "fn_count",
            "coefficient",
            "total_raf_missed",
            "avg_raf_per_miss",
            "example_indices",
        ]
        with open(out_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        logger.info(
            "Wrote errors_by_raf.csv (%d HCCs) to %s", len(rows), out_path
        )

    def _write_fp_by_audit_risk(
        self, comparisons: list[dict], output_dir: Path
    ) -> None:
        """Write fp_by_audit_risk.csv sorted by audit risk.

        Lists every false-positive HCC with an audit-risk tier based on
        its RAF coefficient:
        - high:   coefficient >= 0.5
        - medium: 0.2 <= coefficient < 0.5
        - low:    coefficient < 0.2
        """
        # Aggregate FP counts and example indices per HCC
        fp_agg: dict[str, dict] = {}
        for c in comparisons:
            for h in c["fp_hccs"]:
                if h not in fp_agg:
                    fp_agg[h] = {"fp_count": 0, "indices": []}
                fp_agg[h]["fp_count"] += 1
                fp_agg[h]["indices"].append(str(c["index"]))

        if not fp_agg:
            logger.info(
                "No false positives found; skipping fp_by_audit_risk.csv"
            )
            return

        rows: list[dict] = []
        for hcc, info in fp_agg.items():
            coeff = self._coefficients.get(hcc, 0.0)
            fp_count = info["fp_count"]
            total_raf_overcoded = round(coeff * fp_count, 4)

            if coeff >= 0.5:
                audit_risk = "high"
            elif coeff >= 0.2:
                audit_risk = "medium"
            else:
                audit_risk = "low"

            rows.append({
                "hcc": hcc,
                "fp_count": fp_count,
                "audit_risk": audit_risk,
                "coefficient": coeff,
                "total_raf_overcoded": total_raf_overcoded,
                "example_indices": ";".join(info["indices"]),
            })

        # Sort: high risk first, then by total_raf_overcoded descending
        risk_order = {"high": 0, "medium": 1, "low": 2}
        rows.sort(
            key=lambda r: (risk_order[r["audit_risk"]], -r["total_raf_overcoded"])
        )

        out_path = output_dir / "fp_by_audit_risk.csv"
        fieldnames = [
            "hcc",
            "fp_count",
            "audit_risk",
            "coefficient",
            "total_raf_overcoded",
            "example_indices",
        ]
        with open(out_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        logger.info(
            "Wrote fp_by_audit_risk.csv (%d HCCs) to %s", len(rows), out_path
        )

    def _write_confusion_by_hcc(
        self, comparisons: list[dict], output_dir: Path
    ) -> None:
        """Write confusion_by_hcc.json with per-HCC confusion matrix.

        For each HCC seen in either ground truth or predictions, computes
        TP, FP, FN, TN (where TN = num_examples - TP - FP - FN), plus
        precision, recall, and F1.
        """
        n = len(comparisons)
        if n == 0:
            logger.info(
                "No comparisons; skipping confusion_by_hcc.json"
            )
            return

        # Count TP / FP / FN per HCC
        hcc_tp: dict[str, int] = {}
        hcc_fp: dict[str, int] = {}
        hcc_fn: dict[str, int] = {}

        for c in comparisons:
            for h in c["tp_hccs"]:
                hcc_tp[h] = hcc_tp.get(h, 0) + 1
            for h in c["fp_hccs"]:
                hcc_fp[h] = hcc_fp.get(h, 0) + 1
            for h in c["fn_hccs"]:
                hcc_fn[h] = hcc_fn.get(h, 0) + 1

        all_hccs = sorted(set(hcc_tp) | set(hcc_fp) | set(hcc_fn))

        confusion: dict[str, dict] = {}
        for h in all_hccs:
            tp = hcc_tp.get(h, 0)
            fp = hcc_fp.get(h, 0)
            fn = hcc_fn.get(h, 0)
            tn = n - tp - fp - fn

            precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
            recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
            f1 = (
                round(2 * precision * recall / (precision + recall), 4)
                if (precision + recall) > 0
                else 0.0
            )

            confusion[h] = {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }

        out_path = output_dir / "confusion_by_hcc.json"
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(confusion, fh, indent=2)

        logger.info(
            "Wrote confusion_by_hcc.json (%d HCCs) to %s",
            len(confusion),
            out_path,
        )

    def _write_llm_stats(
        self, comparisons: list[dict], output_dir: Path
    ) -> None:
        """Write llm_stats.json with LLM verifier statistics.

        Extracts supported/unsupported/confidence data from the
        ``pred_icds`` entries in each comparison.  Each ICD prediction
        dict is expected to optionally contain ``"supported"`` (bool)
        and ``"confidence"`` (float) fields.  If none of the comparisons
        contain usable LLM data, writes zero-value stats.
        """
        total_candidates = 0
        total_supported = 0
        total_unsupported = 0
        confidence_values: list[float] = []
        empty_count = 0  # examples where pred_icds is empty or missing

        for c in comparisons:
            pred_icds = c.get("pred_icds", [])
            if not pred_icds:
                empty_count += 1
                continue

            for icd_entry in pred_icds:
                if not isinstance(icd_entry, dict):
                    continue
                # Only count entries that have a "supported" field
                # (indicating they went through LLM verification)
                if "supported" not in icd_entry:
                    continue
                total_candidates += 1
                if icd_entry["supported"]:
                    total_supported += 1
                else:
                    total_unsupported += 1
                conf = icd_entry.get("confidence")
                if conf is not None:
                    try:
                        confidence_values.append(float(conf))
                    except (ValueError, TypeError):
                        pass

        n = len(comparisons)
        llm_empty_rate = round(empty_count / n, 4) if n > 0 else 0.0
        llm_reject_rate = (
            round(total_unsupported / total_candidates, 4)
            if total_candidates > 0
            else 0.0
        )
        avg_confidence = (
            round(sum(confidence_values) / len(confidence_values), 4)
            if confidence_values
            else 0.0
        )

        stats = {
            "llm_empty_rate": llm_empty_rate,
            "llm_reject_rate": llm_reject_rate,
            "total_candidates_verified": total_candidates,
            "total_supported": total_supported,
            "total_unsupported": total_unsupported,
            "avg_confidence": avg_confidence,
        }

        out_path = output_dir / "llm_stats.json"
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(stats, fh, indent=2)

        logger.info("Wrote llm_stats.json to %s", out_path)

    def __repr__(self) -> str:
        return (
            f"EvalRunner(output_dir={self._output_dir!r}, "
            f"coefficients={len(self._coefficients)})"
        )


# ── Utilities ────────────────────────────────────────────────────────


def _json_serializer(obj: Any) -> Any:
    """JSON fallback serializer for non-standard types."""
    if isinstance(obj, set):
        return sorted(obj)
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")
