"""Step 07: Generate dataset quality report.

Creates a comprehensive HTML report summarizing the generated training dataset,
including statistics, distribution charts, sample examples, and quality metrics.

Output: data/output/generation_report.html

Estimated runtime: ~1 minute.
"""

import json
import sys
import logging
import time
import webbrowser
from pathlib import Path
from typing import Any

# ── Project root on sys.path ─────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import yaml
from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")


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


def load_jsonl_sample(filepath: Path, max_examples: int = 5) -> list[dict[str, Any]]:
    """Load a sample of examples from a JSONL file.

    Parameters
    ----------
    filepath : Path
        Path to the JSONL file.
    max_examples : int
        Maximum number of examples to load.

    Returns
    -------
    list[dict]
        Sample of parsed JSON objects.
    """
    examples = []
    if not filepath.exists():
        return examples

    with open(filepath, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_examples:
                break
            line = line.strip()
            if line:
                try:
                    examples.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return examples


def main() -> None:
    setup_logging()
    logger = logging.getLogger(__name__)
    logger.info("=" * 70)
    logger.info("Step 07: Generate Dataset Quality Report")
    logger.info("=" * 70)

    start_time = time.time()

    # ── 1. Load pipeline config ──────────────────────────────────────────
    config_path = PROJECT_ROOT / "config" / "pipeline_config.yaml"
    if not config_path.exists():
        logger.error("Pipeline config not found: %s", config_path)
        sys.exit(1)

    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    paths = config.get("paths", {})
    output_dir = PROJECT_ROOT / paths.get("output_dir", "data/output")
    intermediate_dir = PROJECT_ROOT / paths.get("intermediate_dir", "data/intermediate")

    # ── 2. Load dataset_stats.json ───────────────────────────────────────
    stats_path = output_dir / "dataset_stats.json"
    if not stats_path.exists():
        logger.error(
            "dataset_stats.json not found at %s. "
            "Run Step 06 (06_assemble_dataset.py) first.",
            stats_path,
        )
        sys.exit(1)

    with open(stats_path, "r", encoding="utf-8") as f:
        dataset_stats = json.load(f)

    logger.info("Loaded dataset statistics from: %s", stats_path)

    # Load validation report if available
    validation_report: dict[str, Any] = {}
    validation_report_path = intermediate_dir / "validation_report.json"
    if validation_report_path.exists():
        with open(validation_report_path, "r", encoding="utf-8") as f:
            validation_report = json.load(f)
        logger.info("Loaded validation report from: %s", validation_report_path)

    # ── 3. Load sample examples from train/val/test ──────────────────────
    logger.info("Loading sample examples for display...")

    samples: dict[str, list[dict[str, Any]]] = {}
    for split_name in ["train", "val", "test"]:
        split_path = output_dir / f"{split_name}.jsonl"
        samples[split_name] = load_jsonl_sample(split_path, max_examples=5)
        logger.info(
            "Loaded %d sample examples from %s", len(samples[split_name]), split_name
        )

    # ── 4. Generate HTML report ──────────────────────────────────────────
    logger.info("-" * 50)
    logger.info("Generating HTML report...")

    report_path = output_dir / "generation_report.html"

    try:
        # Try using the dedicated HTMLReportGenerator if available
        from src.reporting.html_report import HTMLReportGenerator

        report_generator = HTMLReportGenerator(output_dir=output_dir)
        # Merge validation report into stats for the generator
        combined_stats = {**dataset_stats}
        if validation_report:
            combined_stats["validation"] = validation_report
        report_path = report_generator.generate(
            stats=combined_stats,
            examples_sample=samples,
        )
        logger.info("Report generated using HTMLReportGenerator.")

    except (ImportError, TypeError) as e:
        logger.info(
            "HTMLReportGenerator not usable (%s). Generating built-in report.", e
        )
        _generate_builtin_report(
            report_path=report_path,
            dataset_stats=dataset_stats,
            validation_report=validation_report,
            samples=samples,
            config=config,
        )

    logger.info("Report saved to: %s", report_path)

    # ── 5. Summary ───────────────────────────────────────────────────────
    elapsed = time.time() - start_time

    logger.info("=" * 70)
    logger.info("Step 07 Complete: Dataset Quality Report")
    logger.info("=" * 70)
    logger.info("Total time:    %.1f seconds", elapsed)
    logger.info("Report path:   %s", report_path)
    logger.info("")

    # Offer to open in browser
    print()
    print(f"  Report generated: {report_path}")
    print()
    try:
        choice = input("  Open report in browser? [Y/n]: ").strip().lower()
        if choice != "n":
            webbrowser.open(report_path.as_uri())
            logger.info("Report opened in browser.")
    except (EOFError, KeyboardInterrupt):
        # Non-interactive mode — skip the prompt
        logger.info("Non-interactive mode detected. Skipping browser open.")

    logger.info("=" * 70)


def _generate_builtin_report(
    report_path: Path,
    dataset_stats: dict[str, Any],
    validation_report: dict[str, Any],
    samples: dict[str, list[dict[str, Any]]],
    config: dict[str, Any],
) -> None:
    """Generate a self-contained HTML report with inline CSS.

    This is a fallback when the HTMLReportGenerator module is not available.

    Parameters
    ----------
    report_path : Path
        Output HTML file path.
    dataset_stats : dict
        Dataset statistics from dataset_stats.json.
    validation_report : dict
        Validation report from validation_report.json.
    samples : dict
        Sample examples from each split.
    config : dict
        Pipeline configuration.
    """
    import html as html_lib
    from datetime import datetime, timezone

    model_version = config.get("model_version", "CMS-HCC-V28-PY2026")
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    # Extract key stats
    total = dataset_stats.get("total_examples", 0)
    positives = dataset_stats.get("positives", 0)
    negatives = dataset_stats.get("negatives", 0)
    neg_pct = dataset_stats.get("negative_pct", 0)
    multilabel = dataset_stats.get("multilabel", 0)
    ml_pct = dataset_stats.get("multilabel_pct", 0)
    unique_icd10 = dataset_stats.get("unique_icd10_codes", 0)
    unique_hccs = dataset_stats.get("unique_hccs", 0)
    splits = dataset_stats.get("splits", {})

    # Build sample HTML
    sample_sections = []
    for split_name, split_samples in samples.items():
        if not split_samples:
            continue
        rows = []
        for ex in split_samples[:3]:
            text = html_lib.escape(str(ex.get("text", ""))[:200])
            codes = ", ".join(ex.get("icd10_codes", [])[:3])
            hccs = ", ".join(ex.get("hcc_codes", [])[:3])
            label = "Positive" if ex.get("is_positive", False) else "Negative"
            rows.append(
                f"<tr><td>{text}...</td><td>{codes}</td><td>{hccs}</td><td>{label}</td></tr>"
            )
        sample_sections.append(
            f"<h3>{split_name.title()} Split Samples</h3>"
            f'<table><thead><tr><th>Text</th><th>ICD-10</th><th>HCC</th><th>Label</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>'
        )

    # Build validation section
    validation_html = ""
    if validation_report:
        val_steps = validation_report.get("steps", {})
        val_rows = []
        for step_name, step_data in val_steps.items():
            detail = ", ".join(f"{k}: {v}" for k, v in step_data.items())
            val_rows.append(f"<tr><td>{step_name}</td><td>{detail}</td></tr>")
        retention = validation_report.get("retention_rate", 0) * 100

        validation_html = f"""
        <h2>Validation Summary</h2>
        <p>Retention rate: <strong>{retention:.1f}%</strong></p>
        <table>
            <thead><tr><th>Step</th><th>Details</th></tr></thead>
            <tbody>{"".join(val_rows)}</tbody>
        </table>
        """

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RA Training Data Factory - Dataset Report</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                line-height: 1.6; color: #333; max-width: 1200px; margin: 0 auto; padding: 20px; }}
        h1 {{ color: #1a5276; border-bottom: 3px solid #2980b9; padding-bottom: 10px; margin-bottom: 20px; }}
        h2 {{ color: #2c3e50; margin-top: 30px; margin-bottom: 15px; }}
        h3 {{ color: #34495e; margin-top: 20px; margin-bottom: 10px; }}
        .meta {{ color: #7f8c8d; font-size: 0.9em; margin-bottom: 20px; }}
        .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                       gap: 15px; margin: 20px 0; }}
        .stat-card {{ background: #f8f9fa; border: 1px solid #dee2e6; border-radius: 8px;
                      padding: 15px; text-align: center; }}
        .stat-card .value {{ font-size: 2em; font-weight: bold; color: #2980b9; }}
        .stat-card .label {{ font-size: 0.85em; color: #7f8c8d; margin-top: 5px; }}
        table {{ width: 100%; border-collapse: collapse; margin: 15px 0; }}
        th, td {{ padding: 10px 12px; text-align: left; border: 1px solid #dee2e6; }}
        th {{ background: #2980b9; color: white; }}
        tr:nth-child(even) {{ background: #f8f9fa; }}
        td {{ font-size: 0.9em; max-width: 400px; overflow: hidden; text-overflow: ellipsis; }}
        .footer {{ margin-top: 40px; padding-top: 15px; border-top: 1px solid #dee2e6;
                   color: #7f8c8d; font-size: 0.85em; }}
    </style>
</head>
<body>
    <h1>RA Training Data Factory - Dataset Report</h1>
    <div class="meta">
        <p>Model: {model_version} | Generated: {generated_at}</p>
    </div>

    <h2>Dataset Overview</h2>
    <div class="stats-grid">
        <div class="stat-card">
            <div class="value">{total:,}</div>
            <div class="label">Total Examples</div>
        </div>
        <div class="stat-card">
            <div class="value">{positives:,}</div>
            <div class="label">Positive Examples</div>
        </div>
        <div class="stat-card">
            <div class="value">{negatives:,}</div>
            <div class="label">Negative ({neg_pct:.1f}%)</div>
        </div>
        <div class="stat-card">
            <div class="value">{multilabel:,}</div>
            <div class="label">Multi-label ({ml_pct:.1f}%)</div>
        </div>
        <div class="stat-card">
            <div class="value">{unique_icd10:,}</div>
            <div class="label">Unique ICD-10 Codes</div>
        </div>
        <div class="stat-card">
            <div class="value">{unique_hccs:,}</div>
            <div class="label">Unique HCCs</div>
        </div>
    </div>

    <h2>Split Sizes</h2>
    <table>
        <thead><tr><th>Split</th><th>Examples</th><th>Percentage</th></tr></thead>
        <tbody>
            {"".join(
                f'<tr><td>{name}</td><td>{count:,}</td>'
                f'<td>{count / max(total, 1) * 100:.1f}%</td></tr>'
                for name, count in splits.items()
            )}
        </tbody>
    </table>

    {validation_html}

    <h2>Sample Examples</h2>
    {"".join(sample_sections)}

    <div class="footer">
        <p>Generated by MedInsight RA Training Data Factory pipeline.</p>
        <p>Pipeline config: config/pipeline_config.yaml</p>
    </div>
</body>
</html>"""

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html_content)


if __name__ == "__main__":
    main()
