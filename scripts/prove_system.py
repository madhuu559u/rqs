#!/usr/bin/env python
"""
prove_system.py — Full end-to-end validation of the RA Engine pipeline.

Validates every component in sequence, saves immutable proof artifacts
with SHA-256 hashes, and prints a clear pass/fail summary.

Usage:
    python scripts/prove_system.py
    python scripts/prove_system.py --output-dir artifacts/proof

Steps:
    1. Print system info (Python, deps, git hash)
    2. Validate environment (OPENAI_API_KEY)
    3. Load & validate CMS V28 reference data
    4. Build ICD TF-IDF index
    5. Analyze a synthetic clinical note through the full pipeline
    6. Validate output against RAEngineOutput Pydantic schema
    7. Run determinism check (eval twice, assert metric equality)
    8. Save all artifacts with SHA-256 manifest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

# Ensure the project root is on sys.path
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("prove_system")


# ── Synthetic clinical note ─────────────────────────────────────────

SYNTHETIC_NOTE = """\
CHIEF COMPLAINT: Follow-up for diabetes management

HISTORY OF PRESENT ILLNESS:
72 year old male with Type 2 diabetes mellitus, hypertension, and chronic kidney disease stage 3.
Patient reports good compliance with metformin 1000mg BID and lisinopril 20mg daily.
HbA1c was 7.2% last month. Blood pressure today 132/78 mmHg.

PAST MEDICAL HISTORY:
- Type 2 diabetes mellitus diagnosed 2015
- Essential hypertension
- CKD stage 3 (eGFR 42)
- Hyperlipidemia

MEDICATIONS:
- Metformin 1000mg BID
- Lisinopril 20mg daily
- Atorvastatin 40mg daily
- Aspirin 81mg daily

ASSESSMENT AND PLAN:
1. Type 2 diabetes - A1C at goal, continue current regimen. Recheck A1C in 3 months.
2. Hypertension - BP controlled on current meds.
3. CKD stage 3 - stable, continue monitoring creatinine and eGFR.
4. Hyperlipidemia - on statin, lipids at goal.
"""

# ── Synthetic eval dataset (3 examples) ────────────────────────────

SYNTHETIC_EVAL_EXAMPLES = [
    {
        "text": SYNTHETIC_NOTE,
        "ground_truth_hccs": ["HCC37", "HCC329"],
        "ground_truth_icds": ["E1165", "N1830"],
    },
    {
        "text": (
            "CHIEF COMPLAINT: COPD exacerbation\n\n"
            "HISTORY OF PRESENT ILLNESS:\n"
            "68 year old female with chronic obstructive pulmonary disease "
            "presenting with increased dyspnea and productive cough for 3 days. "
            "Currently on albuterol and tiotropium inhalers.\n\n"
            "ASSESSMENT AND PLAN:\n"
            "1. COPD exacerbation - start prednisone taper and antibiotics.\n"
        ),
        "ground_truth_hccs": ["HCC280"],
        "ground_truth_icds": ["J449"],
    },
    {
        "text": (
            "CHIEF COMPLAINT: Heart failure follow-up\n\n"
            "HISTORY OF PRESENT ILLNESS:\n"
            "75 year old male with systolic heart failure, EF 35%, NYHA class III. "
            "Reports stable symptoms on current regimen of carvedilol, lisinopril, "
            "and furosemide. No recent hospitalizations.\n\n"
            "ASSESSMENT AND PLAN:\n"
            "1. Systolic heart failure - stable, continue current meds.\n"
        ),
        "ground_truth_hccs": ["HCC222"],
        "ground_truth_icds": ["I5020"],
    },
]


# ── Helpers ─────────────────────────────────────────────────────────

def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_git_hash() -> str:
    """Return the current git commit hash, or 'unavailable'."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=str(_PROJECT_ROOT),
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return "unavailable"


def _get_version(module_name: str) -> str:
    """Safely get version of an installed package."""
    try:
        mod = __import__(module_name)
        return getattr(mod, "__version__", "unknown")
    except ImportError:
        return "not installed"


def _save_json(data: dict, path: Path) -> None:
    """Write dict as formatted JSON to path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)


class StepResult:
    """Outcome of one validation step."""

    def __init__(self, name: str, passed: bool, message: str, data: dict | None = None):
        self.name = name
        self.passed = passed
        self.message = message
        self.data = data or {}

    def __str__(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return f"  [{status}] {self.name}: {self.message}"


# ── Validation steps ───────────────────────────────────────────────


def step_system_info() -> StepResult:
    """Gather system and dependency versions."""
    info = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": _get_git_hash(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dependencies": {
            "torch": _get_version("torch"),
            "transformers": _get_version("transformers"),
            "pydantic": _get_version("pydantic"),
            "openai": _get_version("openai"),
            "scikit-learn": _get_version("sklearn"),
            "numpy": _get_version("numpy"),
        },
        "environment": {
            "OPENAI_API_KEY": "set" if os.getenv("OPENAI_API_KEY") else "NOT SET",
        },
    }
    dep_versions = info["dependencies"]
    dep_str = ", ".join(f"{k}={v}" for k, v in dep_versions.items())
    return StepResult(
        name="System Info",
        passed=True,
        message=f"Python {info['python_version']}, git={info['git_commit'][:8]}, {dep_str}",
        data=info,
    )


def step_check_environment() -> StepResult:
    """Verify OPENAI_API_KEY is set."""
    key = os.getenv("OPENAI_API_KEY")
    if key:
        masked = f"{key[:4]}...{key[-4:]}" if len(key) > 8 else "****"
        return StepResult(
            name="Environment Check",
            passed=True,
            message=f"OPENAI_API_KEY is set ({masked})",
            data={"OPENAI_API_KEY": "present"},
        )
    return StepResult(
        name="Environment Check",
        passed=False,
        message="OPENAI_API_KEY is NOT set -- pipeline will fail at LLM verification",
        data={"OPENAI_API_KEY": "missing"},
    )


def step_load_reference(reference_dir: Path) -> StepResult:
    """Load and validate CMS V28 reference data."""
    try:
        from ra_engine.reference.cms_parser import load_bundle
        from ra_engine.reference.validators import validate_all

        bundle = load_bundle(reference_dir)
        report = validate_all(bundle)

        validation_data = {
            "passed": report.passed,
            "summary": report.summary,
            "checks": [],
        }
        for check in report.checks:
            validation_data["checks"].append({
                "check_name": check.check_name,
                "passed": check.passed,
                "message": check.message,
                "details": check.details[:5],  # Limit detail verbosity
            })

        validation_data["stats"] = {
            "icd_to_hcc_mappings": len(bundle.icd_to_hcc),
            "hcc_labels": len(bundle.hcc_labels),
            "payable_hccs": len(bundle.payable_hccs),
            "hierarchy_groups": len(bundle.hierarchy_groups),
            "hierarchy_pairs": len(bundle.hierarchy_pairs),
            "coefficients": len(bundle.coefficients),
            "interactions": len(bundle.interactions),
        }

        check_summary = ", ".join(
            f"{c.check_name}={'OK' if c.passed else 'FAIL'}"
            for c in report.checks
        )

        return StepResult(
            name="Reference Data",
            passed=report.passed,
            message=(
                f"{len(bundle.payable_hccs)} HCCs, "
                f"{len(bundle.icd_to_hcc)} ICD mappings, "
                f"validation: {check_summary}"
            ),
            data=validation_data,
        )
    except FileNotFoundError as exc:
        return StepResult(
            name="Reference Data",
            passed=False,
            message=f"Missing reference data: {exc}",
            data={"error": str(exc)},
        )
    except Exception as exc:
        return StepResult(
            name="Reference Data",
            passed=False,
            message=f"Failed to load reference data: {exc}",
            data={"error": str(exc)},
        )


def step_build_index(reference_dir: Path) -> StepResult:
    """Build the ICD TF-IDF search index."""
    try:
        from ra_engine.retrieval.icd_catalog import ICDCatalog
        from ra_engine.retrieval.index import ICDIndex

        catalog = ICDCatalog()
        catalog.load_from_csv(
            icd_to_hcc_path=reference_dir / "v28_icd_to_hcc.csv",
            descriptions_path=reference_dir / "icd10_descriptions.csv",
        )

        index = ICDIndex(catalog)
        index.build()

        # Quick sanity search
        test_results = index.search("diabetes chronic kidney", top_k=5)
        top_codes = [(code, round(score, 4)) for code, score in test_results]

        return StepResult(
            name="ICD Index Build",
            passed=index.is_built,
            message=(
                f"Indexed {catalog.size} ICD codes, "
                f"vocab={index.vocabulary_size}, "
                f"test query returned {len(test_results)} results"
            ),
            data={
                "catalog_size": catalog.size,
                "vocabulary_size": index.vocabulary_size,
                "test_query": "diabetes chronic kidney",
                "test_results": top_codes,
            },
        )
    except Exception as exc:
        return StepResult(
            name="ICD Index Build",
            passed=False,
            message=f"Failed to build index: {exc}",
            data={"error": str(exc)},
        )


def step_analyze_note(reference_dir: Path) -> StepResult:
    """Run the full analysis pipeline on a synthetic note."""
    try:
        from ra_engine.inference.analyze import RAEngine

        engine = RAEngine(
            reference_dir=str(reference_dir),
            model_dir=None,
            cache_dir="data/cache",
        )

        start = time.monotonic()
        result = engine.analyze(SYNTHETIC_NOTE)
        elapsed = time.monotonic() - start

        # Validate output schema
        from ra_engine.verifier.schemas import RAEngineOutput

        output_obj = RAEngineOutput.model_validate(result)
        schema_valid = True

        # Summarize
        icd_count = len(result.get("icd_layer", {}).get("supported_icd10", []))
        supported_icds = [
            s for s in result.get("icd_layer", {}).get("supported_icd10", [])
            if s.get("supported")
        ]
        hcc_raw = result.get("hcc_layer", {}).get("supported_hccs_raw", [])
        hcc_payable = result.get("hcc_layer", {}).get("payable_hccs_final", [])
        raf_raw = result.get("raf_layer", {}).get("raf_supported_raw", 0)
        raf_payable = result.get("raf_layer", {}).get("raf_payable_final", 0)

        return StepResult(
            name="Pipeline Analysis",
            passed=schema_valid,
            message=(
                f"Schema valid, {icd_count} ICDs ({len(supported_icds)} supported), "
                f"{len(hcc_raw)} raw HCCs -> {len(hcc_payable)} payable, "
                f"RAF raw={raf_raw:.3f} payable={raf_payable:.3f}, "
                f"elapsed={elapsed:.1f}s"
            ),
            data={
                "schema_valid": schema_valid,
                "elapsed_seconds": round(elapsed, 2),
                "icd_total": icd_count,
                "icd_supported": len(supported_icds),
                "hcc_raw": len(hcc_raw),
                "hcc_payable": len(hcc_payable),
                "raf_supported_raw": raf_raw,
                "raf_payable_final": raf_payable,
                "full_output": result,
            },
        )
    except Exception as exc:
        return StepResult(
            name="Pipeline Analysis",
            passed=False,
            message=f"Pipeline analysis failed: {exc}",
            data={"error": str(exc)},
        )


def step_determinism_check(reference_dir: Path) -> StepResult:
    """Run eval twice on synthetic data and assert metric equality."""
    try:
        from ra_engine.eval.runner import EvalRunner
        from ra_engine.inference.analyze import RAEngine

        engine = RAEngine(
            reference_dir=str(reference_dir),
            model_dir=None,
            cache_dir="data/cache",
        )

        # Write synthetic JSONL to a temp file
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", delete=False, encoding="utf-8"
        ) as tmp:
            for example in SYNTHETIC_EVAL_EXAMPLES:
                tmp.write(json.dumps(example) + "\n")
            tmp_path = Path(tmp.name)

        try:
            # Create two separate eval runners with separate output dirs
            with tempfile.TemporaryDirectory() as tmpdir1, \
                 tempfile.TemporaryDirectory() as tmpdir2:

                runner1 = EvalRunner(
                    analyze_fn=engine.analyze,
                    output_dir=tmpdir1,
                )
                runner2 = EvalRunner(
                    analyze_fn=engine.analyze,
                    output_dir=tmpdir2,
                )

                report1 = runner1.run(dataset_path=tmp_path, split="test")
                report2 = runner2.run(dataset_path=tmp_path, split="test")

                # Compare metrics (excluding timestamp-like fields)
                metrics1 = report1.metrics.copy()
                metrics2 = report2.metrics.copy()

                # Remove any fields that are inherently variable
                for key_to_skip in ("timestamp", "duration_seconds"):
                    metrics1.pop(key_to_skip, None)
                    metrics2.pop(key_to_skip, None)

                # Compare
                is_deterministic = metrics1 == metrics2
                differences = {}
                if not is_deterministic:
                    for key in set(list(metrics1.keys()) + list(metrics2.keys())):
                        v1 = metrics1.get(key)
                        v2 = metrics2.get(key)
                        if v1 != v2:
                            differences[key] = {"run1": v1, "run2": v2}

                return StepResult(
                    name="Determinism Check",
                    passed=is_deterministic,
                    message=(
                        f"{'Deterministic' if is_deterministic else 'NON-DETERMINISTIC'}: "
                        f"{report1.num_examples} examples evaluated twice, "
                        f"{len(differences)} metric differences"
                    ),
                    data={
                        "deterministic": is_deterministic,
                        "num_examples": report1.num_examples,
                        "run1_metrics": metrics1,
                        "run2_metrics": metrics2,
                        "differences": differences,
                    },
                )
        finally:
            tmp_path.unlink(missing_ok=True)

    except Exception as exc:
        return StepResult(
            name="Determinism Check",
            passed=False,
            message=f"Determinism check failed: {exc}",
            data={"error": str(exc)},
        )


# ── Main orchestrator ──────────────────────────────────────────────


def run_proof(output_dir: str = "artifacts/proof", reference_dir: str = "data/reference") -> dict:
    """
    Run the full system proof and save artifacts.

    Parameters
    ----------
    output_dir : str
        Base directory for proof artifacts.
    reference_dir : str
        Path to the CMS V28 reference data directory.

    Returns
    -------
    dict
        Summary with overall pass/fail and per-step results.
    """
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    artifact_dir = Path(output_dir) / timestamp
    artifact_dir.mkdir(parents=True, exist_ok=True)

    reference_path = Path(reference_dir)

    print("=" * 70)
    print("  RA ENGINE SYSTEM PROOF")
    print(f"  Timestamp: {timestamp}")
    print(f"  Artifacts: {artifact_dir}")
    print("=" * 70)
    print()

    results: list[StepResult] = []

    # Step 1: System info
    print("[1/6] Gathering system info...")
    r = step_system_info()
    results.append(r)
    print(r)
    _save_json(r.data, artifact_dir / "system_info.json")
    print()

    # Step 2: Environment check
    print("[2/6] Checking environment...")
    r = step_check_environment()
    results.append(r)
    print(r)
    print()

    # Step 3: Reference data
    print("[3/6] Loading and validating CMS V28 reference data...")
    r = step_load_reference(reference_path)
    results.append(r)
    print(r)
    _save_json(r.data, artifact_dir / "reference_validation.json")
    if not r.passed:
        print("\n  FATAL: Reference data validation failed. Cannot proceed.")
        print("  Run: python -m ra_engine.cli download-cms-v28")
        _save_summary(results, artifact_dir)
        return _build_summary(results, artifact_dir)
    print()

    # Step 4: ICD index build
    print("[4/6] Building ICD TF-IDF search index...")
    r = step_build_index(reference_path)
    results.append(r)
    print(r)
    print()

    # Step 5: Pipeline analysis
    print("[5/6] Analyzing synthetic clinical note through full pipeline...")
    r = step_analyze_note(reference_path)
    results.append(r)
    print(r)
    # Save the full pipeline output (separate from step data)
    sample_output = r.data.get("full_output", {})
    _save_json(
        {
            "note": SYNTHETIC_NOTE,
            "schema_valid": r.data.get("schema_valid", False),
            "elapsed_seconds": r.data.get("elapsed_seconds", 0),
            "output": sample_output,
        },
        artifact_dir / "sample_output.json",
    )
    print()

    # Step 6: Determinism check
    print("[6/6] Running determinism check (eval x2 on synthetic data)...")
    r = step_determinism_check(reference_path)
    results.append(r)
    print(r)
    _save_json(r.data, artifact_dir / "determinism_check.json")
    print()

    # Build and save manifest
    summary = _save_summary(results, artifact_dir)

    # Final report
    passed = all(r.passed for r in results)
    total = len(results)
    passed_count = sum(1 for r in results if r.passed)

    print("=" * 70)
    if passed:
        print(f"  ALL {total} STEPS PASSED")
    else:
        failed = [r.name for r in results if not r.passed]
        print(f"  {passed_count}/{total} STEPS PASSED")
        print(f"  FAILED: {', '.join(failed)}")
    print(f"  Artifacts saved to: {artifact_dir}")
    print("=" * 70)

    return summary


def _build_summary(results: list[StepResult], artifact_dir: Path) -> dict:
    """Build the summary dict from step results."""
    return {
        "overall_passed": all(r.passed for r in results),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "artifact_dir": str(artifact_dir),
        "steps": [
            {
                "name": r.name,
                "passed": r.passed,
                "message": r.message,
            }
            for r in results
        ],
    }


def _save_summary(results: list[StepResult], artifact_dir: Path) -> dict:
    """Build summary, compute manifest, save both."""
    summary = _build_summary(results, artifact_dir)

    # Build SHA-256 manifest of all artifact files (excluding manifest.json itself)
    manifest_entries: dict[str, str] = {}
    for fpath in sorted(artifact_dir.rglob("*")):
        if fpath.is_file() and fpath.name != "manifest.json":
            rel = fpath.relative_to(artifact_dir)
            manifest_entries[str(rel)] = _sha256_file(fpath)

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "artifact_dir": str(artifact_dir),
        "file_count": len(manifest_entries),
        "files": manifest_entries,
        "summary": summary,
    }

    manifest_path = artifact_dir / "manifest.json"
    _save_json(manifest, manifest_path)

    # Append manifest's own hash as self-reference
    manifest["manifest_sha256"] = _sha256_file(manifest_path)
    _save_json(manifest, manifest_path)

    return summary


# ── CLI entry point ────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="RA Engine full system proof and validation",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/proof",
        help="Base directory for proof artifacts (default: artifacts/proof)",
    )
    parser.add_argument(
        "--reference-dir",
        default="data/reference",
        help="Path to CMS V28 reference data (default: data/reference)",
    )
    args = parser.parse_args()

    summary = run_proof(
        output_dir=args.output_dir,
        reference_dir=args.reference_dir,
    )

    sys.exit(0 if summary.get("overall_passed") else 1)


if __name__ == "__main__":
    main()
