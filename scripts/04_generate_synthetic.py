"""Step 04: Generate synthetic training data via OpenAI.

Uses the label space and allocation plan to generate synthetic clinical notes
with ICD-10/HCC labels via the OpenAI API. Supports:
  - Positive examples (RA codes with MEAT evidence)
  - Multi-label examples (comorbid HCC pairs)
  - Negative examples (ruled out, historical, no MEAT, dropped V28)

CRITICAL: This step takes HOURS and costs money. It supports checkpoint-based
resume so interrupted runs can continue where they left off.

Output: data/intermediate/synthetic_raw.jsonl
Checkpoint: data/intermediate/generation_checkpoint.json

Estimated runtime: Several HOURS (API-call dependent).
"""

import json
import os
import sys
import logging
import time
from pathlib import Path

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


def main() -> None:
    setup_logging()
    logger = logging.getLogger(__name__)
    logger.info("=" * 70)
    logger.info("Step 04: Generate Synthetic Training Data")
    logger.info("=" * 70)

    start_time = time.time()

    # ── 1. Load pipeline config and verify API key ───────────────────────
    config_path = PROJECT_ROOT / "config" / "pipeline_config.yaml"
    if not config_path.exists():
        logger.error("Pipeline config not found: %s", config_path)
        sys.exit(1)

    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    paths = config.get("paths", {})
    synthetic_config = config.get("synthetic", {})
    intermediate_dir = PROJECT_ROOT / paths.get("intermediate_dir", "data/intermediate")
    output_dir = PROJECT_ROOT / paths.get("output_dir", "data/output")
    intermediate_dir.mkdir(parents=True, exist_ok=True)

    # Verify OpenAI API key
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        logger.error(
            "OPENAI_API_KEY not found in environment. "
            "Set it in .env or as an environment variable."
        )
        sys.exit(1)
    logger.info("OpenAI API key found (length=%d).", len(api_key))

    # ── 2. Load label_space.json ─────────────────────────────────────────
    label_space_path = output_dir / "label_space.json"
    if not label_space_path.exists():
        logger.error(
            "label_space.json not found at %s. "
            "Run Step 02 (02_build_label_space.py) first.",
            label_space_path,
        )
        sys.exit(1)

    with open(label_space_path, "r", encoding="utf-8") as f:
        label_space = json.load(f)

    total_codes = label_space.get("total_ra_codes", 0)
    total_hccs = label_space.get("total_payment_hccs", 0)
    logger.info(
        "Label space loaded: %d RA codes, %d payment HCCs.", total_codes, total_hccs
    )

    # ── 3. Import generation modules ─────────────────────────────────────
    try:
        from src.synthetic.rate_limiter import RateLimiter
        from src.synthetic.response_parser import ResponseParser
    except ImportError as e:
        logger.error("Failed to import core synthetic modules: %s", e)
        sys.exit(1)

    AllocationPlanner = None
    PromptBuilder = None
    SyntheticGenerator = None

    try:
        from src.synthetic.allocation_planner import AllocationPlanner
    except ImportError:
        logger.warning("AllocationPlanner not available. Using default allocation.")

    try:
        from src.synthetic.prompt_builder import PromptBuilder
    except ImportError:
        logger.warning("PromptBuilder not available.")

    try:
        from src.synthetic.generator import SyntheticGenerator
    except ImportError:
        logger.warning("SyntheticGenerator not available.")

    # ── 4. Build allocation plan ─────────────────────────────────────────
    logger.info("-" * 50)
    logger.info("Building allocation plan...")

    if AllocationPlanner is not None:
        planner = AllocationPlanner(
            label_space=label_space,
            config=config,  # Full pipeline config (planner reads config.synthetic.allocation)
        )
        allocation_plan = planner.plan()

        summary = allocation_plan.get("summary", {})
        logger.info(
            "Allocation plan: %d HCC groups, %d estimated examples, est. cost $%.2f",
            summary.get("total_hcc_groups", 0),
            summary.get("total_examples", 0),
            summary.get("total_cost_estimate_usd", 0),
        )
    else:
        logger.info("Building default allocation plan from label space...")
        allocation_plan = _build_default_allocation(label_space, config)

    # ── 5. Set up rate limiter, parser, prompt builder ───────────────────
    rate_config = synthetic_config.get("rate_limit", {})
    rate_limiter = RateLimiter(
        requests_per_minute=rate_config.get("requests_per_minute", 500),
        tokens_per_minute=rate_config.get("tokens_per_minute", 200_000),
        max_retries=rate_config.get("max_retries", 5),
        base_backoff=rate_config.get("base_backoff_seconds", 2.0),
    )

    response_parser = ResponseParser(label_space=label_space)

    if PromptBuilder is not None:
        prompt_builder = PromptBuilder(
            label_space=label_space,
            config=config,  # Full pipeline config (builder reads config.synthetic.style_distribution)
        )
    else:
        logger.error("PromptBuilder is required for synthetic generation.")
        sys.exit(1)

    # ── 6. Run generation ────────────────────────────────────────────────
    logger.info("-" * 50)
    logger.info("Starting synthetic data generation...")
    logger.info(
        "Model: %s | Temperature: %s | Batch size: %s",
        synthetic_config.get("model", "gpt-4o-mini"),
        synthetic_config.get("temperature", 0.8),
        synthetic_config.get("batch_size", 10),
    )

    if SyntheticGenerator is None:
        logger.error(
            "SyntheticGenerator module not found. "
            "Ensure src/synthetic/generator.py exists."
        )
        sys.exit(1)

    try:
        generator = SyntheticGenerator(
            config=config,  # Full pipeline config (generator reads config.synthetic)
            prompt_builder=prompt_builder,
            response_parser=response_parser,
            rate_limiter=rate_limiter,
        )

        # generate_all handles its own checkpointing internally
        output_path = generator.generate_all(
            allocation_plan=allocation_plan,
            label_space=label_space,
            output_dir=intermediate_dir,
        )

        gen_stats = generator.get_stats()
        logger.info("Generation stats: %s", gen_stats)

    except KeyboardInterrupt:
        logger.warning(
            "Generation interrupted by user. "
            "Progress has been checkpointed — re-run this step to resume."
        )
        return
    except Exception as e:
        logger.error("Generation failed: %s", e, exc_info=True)
        logger.error(
            "Progress has been checkpointed. Re-run this step to resume."
        )
        sys.exit(1)

    # ── 7. Summary ───────────────────────────────────────────────────────
    elapsed = time.time() - start_time
    hours = elapsed / 3600
    minutes = (elapsed % 3600) / 60

    # Count output examples
    output_file = intermediate_dir / "synthetic_raw.jsonl"
    example_count = 0
    if output_file.exists():
        with open(output_file, "r", encoding="utf-8") as f:
            example_count = sum(1 for _ in f)

    rl_stats = rate_limiter.get_stats()
    parser_stats = response_parser.get_stats()

    logger.info("=" * 70)
    logger.info("Step 04 Complete: Synthetic Data Generation")
    logger.info("=" * 70)
    logger.info("Total time:           %dh %dm (%.0f seconds)", int(hours), int(minutes), elapsed)
    logger.info("Examples generated:   %d", example_count)
    logger.info("API requests:         %d", rl_stats.get("total_requests", 0))
    logger.info("Total tokens:         %d", rl_stats.get("total_tokens", 0))
    logger.info("Rate limit waits:     %.1fs", rl_stats.get("total_wait_seconds", 0))
    logger.info("Parser acceptance:    %.1f%%", parser_stats.get("acceptance_rate", 0) * 100)
    logger.info("Output file:          %s", output_file)
    logger.info("=" * 70)


def _build_default_allocation(
    label_space: dict, config: dict
) -> dict:
    """Build a simple allocation plan when AllocationPlanner is not available.

    Produces a plan in the same format as AllocationPlanner.plan() so the
    SyntheticGenerator can consume it directly.
    """
    hcc_groups = label_space.get("hcc_groups", {})
    alloc_config = config.get("synthetic", {}).get("allocation", {})
    default_per_code = alloc_config.get("tier_2", {}).get("examples_per_code", 20)
    negative_ratio = alloc_config.get("negative_ratio", 0.20)

    plan = {}
    for hcc_code, group in hcc_groups.items():
        icd10_codes = group.get("icd10_codes", [])
        code_count = len(icd10_codes)
        if code_count == 0:
            continue

        total_positive = default_per_code * code_count
        total_negative = max(1, int(total_positive * negative_ratio))

        plan[hcc_code] = {
            "description": group.get("description", ""),
            "codes": icd10_codes,
            "code_count": code_count,
            "examples_per_code": default_per_code,
            "total_positive": total_positive,
            "total_negative": total_negative,
            "total_multilabel": 0,
            "tier": 2,
        }

    # Summary
    total_pos = sum(v["total_positive"] for v in plan.values())
    total_neg = sum(v["total_negative"] for v in plan.values())
    plan["summary"] = {
        "total_hcc_groups": len(plan),
        "total_examples": total_pos + total_neg,
        "total_positive": total_pos,
        "total_negative": total_neg,
        "total_multilabel": 0,
    }

    return plan


if __name__ == "__main__":
    main()
