"""Run the entire RA Training Data Factory pipeline end-to-end.

Orchestrates all 7 pipeline steps in sequence, with error handling,
timing, and optional step-skipping for iterative development.

Usage:
    python scripts/run_all.py                       # Full pipeline
    python scripts/run_all.py --skip-mimic          # Skip MIMIC-IV step
    python scripts/run_all.py --skip-synthetic      # Skip generation (use cached)
    python scripts/run_all.py --resume              # Resume interrupted generation
    python scripts/run_all.py --start-from 5        # Start from step 5
    python scripts/run_all.py --only 4              # Run only step 4
"""

import argparse
import importlib.util
import subprocess
import sys
import logging
import time
from pathlib import Path
from typing import Any

# ── Project root on sys.path ─────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")


# ── Pipeline step definitions ────────────────────────────────────────────────

PIPELINE_STEPS: list[dict[str, Any]] = [
    {
        "number": 1,
        "name": "Download Reference Data",
        "script": "01_download_reference_data.py",
        "estimated_time": "~2 min",
        "skippable_flag": None,
    },
    {
        "number": 2,
        "name": "Build Label Space",
        "script": "02_build_label_space.py",
        "estimated_time": "~1 min",
        "skippable_flag": None,
    },
    {
        "number": 3,
        "name": "Process MIMIC-IV",
        "script": "03_process_mimic.py",
        "estimated_time": "~10 min",
        "skippable_flag": "skip_mimic",
    },
    {
        "number": 4,
        "name": "Generate Synthetic Data",
        "script": "04_generate_synthetic.py",
        "estimated_time": "HOURS",
        "skippable_flag": "skip_synthetic",
    },
    {
        "number": 5,
        "name": "Validate Data",
        "script": "05_validate_data.py",
        "estimated_time": "~5 min",
        "skippable_flag": None,
    },
    {
        "number": 6,
        "name": "Assemble Dataset",
        "script": "06_assemble_dataset.py",
        "estimated_time": "~2 min",
        "skippable_flag": None,
    },
    {
        "number": 7,
        "name": "Generate Report",
        "script": "07_generate_report.py",
        "estimated_time": "~1 min",
        "skippable_flag": None,
    },
]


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


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run the RA Training Data Factory pipeline end-to-end.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/run_all.py                    Run full pipeline
  python scripts/run_all.py --skip-mimic       Skip MIMIC-IV processing
  python scripts/run_all.py --skip-synthetic   Skip synthetic generation (use cached data)
  python scripts/run_all.py --resume           Resume interrupted synthetic generation
  python scripts/run_all.py --start-from 5     Start from step 5 (validate)
  python scripts/run_all.py --only 4           Run only step 4 (generate)
""",
    )

    parser.add_argument(
        "--skip-mimic",
        action="store_true",
        help="Skip MIMIC-IV processing (Step 3). Useful when MIMIC data is unavailable.",
    )
    parser.add_argument(
        "--skip-synthetic",
        action="store_true",
        help="Skip synthetic generation (Step 4). Uses cached synthetic_raw.jsonl.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume interrupted synthetic generation from checkpoint.",
    )
    parser.add_argument(
        "--start-from",
        type=int,
        default=1,
        choices=range(1, 8),
        metavar="STEP",
        help="Start from a specific step number (1-7). Useful for re-running later steps.",
    )
    parser.add_argument(
        "--only",
        type=int,
        default=None,
        choices=range(1, 8),
        metavar="STEP",
        help="Run only a specific step number (1-7).",
    )
    parser.add_argument(
        "--no-report-prompt",
        action="store_true",
        help="Skip the browser-open prompt in Step 7 (for non-interactive environments).",
    )

    return parser.parse_args()


def run_step(
    step: dict[str, Any],
    args: argparse.Namespace,
    logger: logging.Logger,
) -> tuple[bool, float]:
    """Run a single pipeline step as a subprocess.

    Parameters
    ----------
    step : dict
        Step definition from PIPELINE_STEPS.
    args : argparse.Namespace
        Parsed command-line arguments.
    logger : logging.Logger
        Logger instance.

    Returns
    -------
    tuple[bool, float]
        (success, elapsed_seconds)
    """
    step_num = step["number"]
    step_name = step["name"]
    script_name = step["script"]

    script_path = PROJECT_ROOT / "scripts" / script_name
    if not script_path.exists():
        logger.error("Script not found: %s", script_path)
        return False, 0.0

    logger.info("")
    logger.info("*" * 70)
    logger.info("  STEP %d: %s", step_num, step_name)
    logger.info("  Script: %s", script_name)
    logger.info("  Estimated time: %s", step["estimated_time"])
    logger.info("*" * 70)
    logger.info("")

    step_start = time.time()

    try:
        # Build the command
        cmd = [sys.executable, str(script_path)]

        # Run as subprocess to isolate each step
        result = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            timeout=_get_step_timeout(step_num),
            # Let stdout/stderr flow to the console
            # so users can see real-time progress
        )

        elapsed = time.time() - step_start

        if result.returncode == 0:
            logger.info(
                "Step %d (%s) completed successfully in %.1f seconds.",
                step_num, step_name, elapsed,
            )
            return True, elapsed
        else:
            logger.error(
                "Step %d (%s) failed with exit code %d after %.1f seconds.",
                step_num, step_name, result.returncode, elapsed,
            )
            return False, elapsed

    except subprocess.TimeoutExpired:
        elapsed = time.time() - step_start
        logger.error(
            "Step %d (%s) timed out after %.1f seconds.",
            step_num, step_name, elapsed,
        )
        return False, elapsed
    except KeyboardInterrupt:
        elapsed = time.time() - step_start
        logger.warning(
            "Step %d (%s) interrupted by user after %.1f seconds.",
            step_num, step_name, elapsed,
        )
        raise
    except Exception as e:
        elapsed = time.time() - step_start
        logger.error(
            "Step %d (%s) encountered an unexpected error after %.1f seconds: %s",
            step_num, step_name, elapsed, e,
        )
        return False, elapsed


def _get_step_timeout(step_num: int) -> int:
    """Return the subprocess timeout in seconds for a given step.

    Parameters
    ----------
    step_num : int
        Pipeline step number (1-7).

    Returns
    -------
    int
        Timeout in seconds.
    """
    timeouts = {
        1: 600,       # 10 minutes (downloads)
        2: 300,       # 5 minutes
        3: 3600,      # 1 hour (MIMIC processing)
        4: 86400,     # 24 hours (synthetic generation)
        5: 1800,      # 30 minutes
        6: 600,       # 10 minutes
        7: 300,       # 5 minutes
    }
    return timeouts.get(step_num, 3600)


def format_duration(seconds: float) -> str:
    """Format a duration in seconds as a human-readable string.

    Parameters
    ----------
    seconds : float
        Duration in seconds.

    Returns
    -------
    str
        Formatted string like "1h 23m 45s" or "2m 30s" or "15.2s".
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.0f}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours}h {minutes}m {secs:.0f}s"


def main() -> None:
    setup_logging()
    logger = logging.getLogger(__name__)
    args = parse_args()

    logger.info("")
    logger.info("=" * 70)
    logger.info("  MedInsight RA Training Data Factory")
    logger.info("  CMS-HCC V28 ML Training Pipeline")
    logger.info("=" * 70)
    logger.info("")

    total_start = time.time()

    # Determine which steps to run
    if args.only is not None:
        steps_to_run = [s for s in PIPELINE_STEPS if s["number"] == args.only]
        logger.info("Running only Step %d.", args.only)
    else:
        steps_to_run = [s for s in PIPELINE_STEPS if s["number"] >= args.start_from]
        if args.start_from > 1:
            logger.info("Starting from Step %d.", args.start_from)

    # Apply skip flags
    skip_flags = {
        "skip_mimic": args.skip_mimic,
        "skip_synthetic": args.skip_synthetic,
    }

    # Print execution plan
    logger.info("Execution plan:")
    for step in steps_to_run:
        flag = step.get("skippable_flag")
        skip = flag and skip_flags.get(flag, False)
        status = "SKIP" if skip else "RUN"
        logger.info(
            "  [%s] Step %d: %-30s (%s)",
            status, step["number"], step["name"], step["estimated_time"],
        )
    logger.info("")

    # Run the pipeline
    step_results: list[dict[str, Any]] = []
    failed = False

    for step in steps_to_run:
        step_num = step["number"]
        step_name = step["name"]
        flag = step.get("skippable_flag")

        # Check if step should be skipped
        if flag and skip_flags.get(flag, False):
            logger.info("Skipping Step %d: %s (--skip flag)", step_num, step_name)
            step_results.append({
                "number": step_num,
                "name": step_name,
                "status": "SKIPPED",
                "elapsed": 0.0,
            })
            continue

        # Run the step
        try:
            success, elapsed = run_step(step, args, logger)
        except KeyboardInterrupt:
            logger.warning("")
            logger.warning("Pipeline interrupted by user at Step %d.", step_num)
            step_results.append({
                "number": step_num,
                "name": step_name,
                "status": "INTERRUPTED",
                "elapsed": 0.0,
            })
            failed = True
            break

        step_results.append({
            "number": step_num,
            "name": step_name,
            "status": "OK" if success else "FAILED",
            "elapsed": elapsed,
        })

        if not success:
            logger.error("")
            logger.error(
                "Pipeline stopped at Step %d (%s). "
                "Fix the issue and re-run with --start-from %d to resume.",
                step_num, step_name, step_num,
            )
            failed = True
            break

    # ── Final summary ────────────────────────────────────────────────────
    total_elapsed = time.time() - total_start

    logger.info("")
    logger.info("=" * 70)
    logger.info("  PIPELINE SUMMARY")
    logger.info("=" * 70)
    logger.info("")
    logger.info("  %-5s %-30s %-12s %s", "Step", "Name", "Status", "Time")
    logger.info("  %s", "-" * 65)

    for result in step_results:
        status_marker = {
            "OK": "[OK]",
            "FAILED": "[FAIL]",
            "SKIPPED": "[SKIP]",
            "INTERRUPTED": "[INT]",
        }.get(result["status"], "[??]")

        elapsed_str = format_duration(result["elapsed"]) if result["elapsed"] > 0 else "-"
        logger.info(
            "  %-5d %-30s %-12s %s",
            result["number"],
            result["name"],
            status_marker,
            elapsed_str,
        )

    logger.info("  %s", "-" * 65)
    logger.info("  %-5s %-30s %-12s %s", "", "TOTAL", "", format_duration(total_elapsed))
    logger.info("")

    # Show output paths
    paths_config = {}
    try:
        import yaml
        config_path = PROJECT_ROOT / "config" / "pipeline_config.yaml"
        if config_path.exists():
            with open(config_path, encoding="utf-8") as f:
                pipeline_config = yaml.safe_load(f)
            paths_config = pipeline_config.get("paths", {})
    except Exception:
        pass

    output_dir = PROJECT_ROOT / paths_config.get("output_dir", "data/output")

    if not failed:
        logger.info("  Pipeline completed successfully!")
        logger.info("")
        logger.info("  Output files:")
        for fname in ["train.jsonl", "val.jsonl", "test.jsonl", "label_space.json",
                       "dataset_stats.json", "generation_report.html"]:
            fpath = output_dir / fname
            if fpath.exists():
                size_mb = fpath.stat().st_size / (1024 * 1024)
                logger.info("    %s (%.2f MB)", fpath, size_mb)
            else:
                logger.info("    %s (not found)", fpath)
    else:
        logger.error("  Pipeline did NOT complete successfully.")
        logger.error("  Check the logs above for error details.")

    logger.info("")
    logger.info("=" * 70)

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
