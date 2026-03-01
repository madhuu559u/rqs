"""Generate synthetic clinical notes to fill gaps in ICD-10 code coverage.

For each ICD-10 code that has fewer than the target number of examples (50),
generates synthetic clinical notes using GPT-4o-mini.

Uses varied note styles (SOAP, A&P, H&P, Discharge Summary, Progress Note)
and clinical scenarios to create diverse training data.

Usage:
    python scripts/mimic/03_fill_gaps_synthetic.py
    python scripts/mimic/03_fill_gaps_synthetic.py --max-cost 10.0
    python scripts/mimic/03_fill_gaps_synthetic.py --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Load .env for API key
env_path = PROJECT_ROOT / ".env"
if env_path.exists():
    for line in open(env_path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip())


NOTE_STYLES = [
    "SOAP note (Subjective, Objective, Assessment, Plan)",
    "Assessment and Plan section only",
    "History and Physical (H&P) note",
    "Discharge Summary",
    "Progress Note",
    "Outpatient clinic visit note",
    "Emergency department note",
    "Consultation note",
]

PATIENT_DEMOGRAPHICS = [
    "45-year-old male",
    "62-year-old female",
    "73-year-old male",
    "55-year-old female",
    "38-year-old male",
    "68-year-old female",
    "81-year-old male",
    "50-year-old female",
    "29-year-old male",
    "77-year-old female",
]

MEAT_ELEMENTS = [
    "MEAT (Monitored, Evaluated, Assessed, Treated)",
    "Focus on treatment and medication changes",
    "Focus on lab results and clinical evaluation",
    "Focus on monitoring and follow-up planning",
    "Focus on assessment and differential diagnosis",
]


def build_prompt(
    icd10_code: str,
    description: str,
    hcc_code: str,
    hcc_description: str,
    variant_num: int,
) -> str:
    """Build a prompt for generating a synthetic clinical note."""
    style = NOTE_STYLES[variant_num % len(NOTE_STYLES)]
    demographic = PATIENT_DEMOGRAPHICS[variant_num % len(PATIENT_DEMOGRAPHICS)]
    meat = MEAT_ELEMENTS[variant_num % len(MEAT_ELEMENTS)]

    # Add some clinical variety
    comorbidities_options = [
        "Include 1-2 common comorbidities (e.g., hypertension, hyperlipidemia).",
        "Patient has multiple comorbidities typical for this condition.",
        "Relatively healthy patient with few other conditions.",
        "Complex patient with several chronic conditions.",
        "Include relevant complications of the primary diagnosis.",
    ]
    comorbidity = comorbidities_options[variant_num % len(comorbidities_options)]

    return f"""Generate a realistic clinical note for a {demographic} patient.

PRIMARY DIAGNOSIS: {icd10_code} - {description}
HCC Category: {hcc_code} - {hcc_description}

Requirements:
- Write as a {style}
- Include {meat} documentation elements
- {comorbidity}
- Include specific clinical details: vital signs, lab values, imaging results as appropriate
- Include specific medication names and dosages
- Use standard medical abbreviations
- The note should clearly support the diagnosis of {icd10_code}
- Do NOT mention the ICD-10 code or HCC code in the note text
- Write 150-400 words
- Make it realistic - as if written by a physician

Output ONLY the clinical note text, nothing else."""


async def generate_batch(
    prompts: list[dict],
    api_key: str,
    model: str = "gpt-4o-mini",
    max_concurrent: int = 20,
    max_retries: int = 3,
) -> list[dict]:
    """Generate synthetic notes using OpenAI API with async batching."""
    try:
        from openai import AsyncOpenAI
    except ImportError:
        logger.error("openai package not installed. Run: pip install openai")
        sys.exit(1)

    client = AsyncOpenAI(api_key=api_key)
    semaphore = asyncio.Semaphore(max_concurrent)
    results = []

    async def generate_one(prompt_data: dict) -> dict | None:
        async with semaphore:
            for attempt in range(max_retries):
                try:
                    response = await client.chat.completions.create(
                        model=model,
                        messages=[
                            {"role": "system", "content": "You are a physician writing clinical documentation."},
                            {"role": "user", "content": prompt_data["prompt"]},
                        ],
                        temperature=0.9,
                        max_tokens=800,
                    )
                    text = response.choices[0].message.content.strip()
                    if len(text) < 50:
                        continue

                    return {
                        "id": prompt_data["id"],
                        "text": text,
                        "icd10_codes": prompt_data["icd10_codes"],
                        "hcc_codes": prompt_data["hcc_codes"],
                        "is_positive": True,
                        "source": "synthetic-gap-fill",
                        "icd10_code_primary": prompt_data["primary_code"],
                        "input_tokens": response.usage.prompt_tokens,
                        "output_tokens": response.usage.completion_tokens,
                    }
                except Exception as e:
                    if attempt < max_retries - 1:
                        await asyncio.sleep(2 ** attempt)
                    else:
                        logger.warning("Failed after %d retries for %s: %s",
                                       max_retries, prompt_data["primary_code"], e)
            return None

    # Process in chunks to show progress
    chunk_size = 100
    for i in range(0, len(prompts), chunk_size):
        chunk = prompts[i:i + chunk_size]
        tasks = [generate_one(p) for p in chunk]
        chunk_results = await asyncio.gather(*tasks)
        for r in chunk_results:
            if r is not None:
                results.append(r)
        logger.info("  Progress: %d / %d generated", len(results), len(prompts))

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Fill gaps with synthetic data")
    parser.add_argument("--max-cost", type=float, default=15.0,
                        help="Maximum estimated cost in USD")
    parser.add_argument("--dry-run", action="store_true",
                        help="Just show what would be generated")
    parser.add_argument("--max-concurrent", type=int, default=20)
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    args = parser.parse_args()

    combined_dir = PROJECT_ROOT / "data" / "combined"
    output_dir = PROJECT_ROOT / "data" / "combined"

    logger.info("=" * 70)
    logger.info("SYNTHETIC DATA GAP FILLER")
    logger.info("=" * 70)

    # Load gaps
    gaps_path = combined_dir / "gaps.json"
    if not gaps_path.exists():
        logger.error("Gap report not found. Run 02_select_top_codes.py first.")
        sys.exit(1)

    with open(gaps_path, "r", encoding="utf-8") as f:
        gap_report = json.load(f)

    gaps = gap_report["gaps"]
    total_needed = gap_report["total_synthetic_needed"]

    logger.info("Codes needing data: %d", len(gaps))
    logger.info("Total examples needed: %d", total_needed)

    # Load code info
    label_space_path = PROJECT_ROOT / "data" / "output" / "label_space.json"
    with open(label_space_path, "r", encoding="utf-8") as f:
        ls = json.load(f)
    all_codes = ls.get("codes", {})
    hcc_groups = ls.get("hcc_groups", {})

    # Estimate cost
    # GPT-4o-mini: ~$0.15/1M input, ~$0.60/1M output
    est_input_tokens = total_needed * 350  # ~350 tokens per prompt
    est_output_tokens = total_needed * 400  # ~400 tokens per response
    est_cost = (est_input_tokens * 0.15 / 1_000_000) + (est_output_tokens * 0.60 / 1_000_000)

    logger.info("Estimated cost: $%.2f (input: %dK tokens, output: %dK tokens)",
                 est_cost, est_input_tokens // 1000, est_output_tokens // 1000)

    if est_cost > args.max_cost:
        logger.warning("Estimated cost ($%.2f) exceeds max ($%.2f).", est_cost, args.max_cost)
        logger.warning("Reducing to fit budget...")
        # Reduce proportionally
        ratio = args.max_cost / est_cost
        for g in gaps:
            g["needed"] = max(1, int(g["needed"] * ratio))
        total_needed = sum(g["needed"] for g in gaps)
        logger.info("Adjusted total: %d examples", total_needed)

    if args.dry_run:
        logger.info("\nDRY RUN -- would generate %d examples for %d codes", total_needed, len(gaps))
        logger.info("Top 20 gaps:")
        for g in sorted(gaps, key=lambda x: x["needed"], reverse=True)[:20]:
            logger.info("  %s: +%d examples needed (have %d) %s",
                         g["code"], g["needed"], g["current_count"],
                         g["description"][:40])
        return

    # Check API key
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        logger.error("OPENAI_API_KEY not set. Add it to .env file.")
        sys.exit(1)

    # Build prompts
    logger.info("-" * 50)
    logger.info("Building prompts for %d examples...", total_needed)

    prompts = []
    for g in gaps:
        code = g["code"]
        code_info = all_codes.get(code, {})
        description = g.get("description", "") or code_info.get("description", "")
        hcc_code = g.get("hcc_code", "") or code_info.get("hcc_code", "")
        hcc_desc = ""
        if hcc_code:
            hcc_group = hcc_groups.get(hcc_code, {})
            hcc_desc = hcc_group.get("description", "")

        for variant in range(g["needed"]):
            prompt_text = build_prompt(code, description, hcc_code, hcc_desc, variant)

            # Determine HCC codes
            hcc_codes = [hcc_code] if hcc_code else []

            prompts.append({
                "id": f"synth_gap_{code}_{variant:03d}",
                "prompt": prompt_text,
                "primary_code": code,
                "icd10_codes": [code],
                "hcc_codes": hcc_codes,
            })

    random.shuffle(prompts)  # Shuffle to spread API load across codes
    logger.info("Total prompts: %d", len(prompts))

    # Generate
    logger.info("Generating synthetic notes...")
    start_time = time.time()
    results = asyncio.run(generate_batch(
        prompts, api_key,
        model=args.model,
        max_concurrent=args.max_concurrent,
    ))
    elapsed = time.time() - start_time

    # Calculate actual cost
    total_input = sum(r.get("input_tokens", 0) for r in results)
    total_output = sum(r.get("output_tokens", 0) for r in results)
    actual_cost = (total_input * 0.15 / 1_000_000) + (total_output * 0.60 / 1_000_000)

    logger.info("=" * 70)
    logger.info("GENERATION COMPLETE")
    logger.info("=" * 70)
    logger.info("Generated: %d / %d examples", len(results), len(prompts))
    logger.info("Time: %.1f minutes", elapsed / 60)
    logger.info("Cost: $%.2f (input: %dK, output: %dK tokens)",
                 actual_cost, total_input // 1000, total_output // 1000)

    # Save
    output_path = output_dir / "synthetic_gap_fill.jsonl"
    with open(output_path, "w", encoding="utf-8") as f:
        for r in results:
            # Clean up: remove token counts from saved data
            save_r = {k: v for k, v in r.items() if k not in ("input_tokens", "output_tokens")}
            f.write(json.dumps(save_r, ensure_ascii=False) + "\n")

    logger.info("Saved: %s (%d examples)", output_path, len(results))

    # Per-code counts
    from collections import Counter
    code_counts: Counter = Counter()
    for r in results:
        code_counts[r["icd10_code_primary"]] += 1

    logger.info("\nGeneration by code (top 20):")
    for code, count in code_counts.most_common(20):
        logger.info("  %s: %d generated", code, count)


if __name__ == "__main__":
    main()
