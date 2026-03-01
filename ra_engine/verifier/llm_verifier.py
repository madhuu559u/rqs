"""OpenAI-based LLM verifier for ICD/HCC code evidence validation.

Uses strict JSON mode (response_format=json_object) to produce structured
verification of candidate codes against clinical note text.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI, APIError, APIConnectionError, RateLimitError

from ra_engine.verifier.cache import VerifierCache
from ra_engine.verifier.schemas import (
    EvidenceSpan,
    LLMVerifiedICD,
    LLMVerifierResponse,
    MEATEvidence,
    SpecificityChoice,
)

load_dotenv()

logger = logging.getLogger(__name__)

_MAX_RETRIES = 3
_INITIAL_BACKOFF_S = 1.0


class LLMVerifier:
    """Verifies candidate ICD/HCC codes against clinical note text via OpenAI.

    Produces structured evidence spans, MEAT elements, specificity
    justifications, and confidence scores.  All responses are cached
    by note hash to avoid redundant API calls.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o",
        cache_dir: str = "data/cache",
    ) -> None:
        resolved_key = api_key or os.getenv("OPENAI_API_KEY")
        if not resolved_key:
            raise ValueError(
                "No OpenAI API key provided. Pass api_key= or set "
                "OPENAI_API_KEY in the environment / .env file."
            )
        self._model = model
        self._client = OpenAI(api_key=resolved_key)
        self._cache = VerifierCache(cache_dir=cache_dir)
        logger.info(
            "LLMVerifier initialized  model=%s  cache_dir=%s",
            model,
            cache_dir,
        )

    # ── public API ───────────────────────────────────────────────

    def verify(
        self,
        note_text: str,
        candidate_icd_codes: list[str],
        candidate_hcc_codes: list[str] | None = None,
    ) -> LLMVerifierResponse:
        """Verify candidate codes against *note_text*.

        1. Compute deterministic hash of note + candidates.
        2. Return cached result if available.
        3. Otherwise call OpenAI with strict JSON mode.
        4. Parse, cache, and return the structured response.
        """
        if candidate_hcc_codes is None:
            candidate_hcc_codes = []

        note_hash = self._compute_note_hash(note_text, candidate_icd_codes)

        # ── cache lookup ─────────────────────────────────────────
        cached = self._cache.get(note_hash)
        if cached is not None:
            logger.info("Returning cached verifier response  hash=%s", note_hash[:16])
            return cached

        # ── build messages ───────────────────────────────────────
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(
            note_text, candidate_icd_codes, candidate_hcc_codes,
        )

        # ── call OpenAI with retry ───────────────────────────────
        raw_json = self._call_with_retry(system_prompt, user_prompt)

        # ── parse ────────────────────────────────────────────────
        response = self._parse_response(raw_json)
        response.model_used = self._model
        response.cached = False

        # ── cache ────────────────────────────────────────────────
        self._cache.put(note_hash, response)

        return response

    # ── prompt construction ──────────────────────────────────────

    @staticmethod
    def _build_system_prompt() -> str:
        return (
            "You are a clinical coding verification engine.  You receive a "
            "clinical note and a list of candidate ICD-10-CM codes.  For each "
            "candidate code you MUST produce a structured JSON object.\n\n"
            "## Rules\n"
            "1. **Evidence spans**: Find the EXACT text in the note that "
            "supports each code.  Report `start` (0-based character index) "
            "and `end` (exclusive) so that `note_text[start:end]` reproduces "
            "the evidence verbatim.  Include the `section` header the span "
            "falls under (e.g. \"Assessment\", \"Plan\", \"HPI\").\n"
            "2. **MEAT**: For each code identify which MEAT elements are "
            "documented:\n"
            "   - **Monitor** — labs, vitals, imaging ordered or reviewed\n"
            "   - **Evaluate** — history/exam findings, diagnostic workup\n"
            "   - **Assess** — clinical judgment, staging, status\n"
            "   - **Treat** — medications, procedures, referrals, counseling\n"
            "   List short free-text descriptions for each element found.\n"
            "3. **Specificity**: If a more-specific code was chosen over a "
            "less-specific alternative, list the rejected codes in "
            "`chosen_over` and explain `why`.\n"
            "4. **Confidence**: Assign a float 0.0–1.0 reflecting how "
            "strongly the note supports the code.  >=0.85 = strong, "
            "0.5–0.84 = moderate, <0.5 = weak.\n"
            "5. **Reasoning**: One or two sentences explaining your decision.\n"
            "6. **supported**: Set to `true` only when the note contains "
            "clear, affirmative clinical evidence for the code.  If the "
            "condition is negated, historical-only, hypothetical, or "
            "family-history-only, set `supported` to `false`.\n"
            "7. **NEVER hallucinate** — if a code has no supporting text, "
            "set `supported=false`, provide empty evidence spans, and "
            "explain in `reasoning`.\n\n"
            "## Output format (strict JSON)\n"
            "Return a single JSON object with this schema:\n"
            "```\n"
            "{\n"
            '  "verified_codes": [\n'
            "    {\n"
            '      "code": "E11.9",\n'
            '      "description": "Type 2 diabetes mellitus without complications",\n'
            '      "supported": true,\n'
            '      "evidence_spans": [\n'
            '        {"start": 120, "end": 155, "text": "...", "section": "Assessment"}\n'
            "      ],\n"
            '      "meat": {\n'
            '        "monitor": ["HbA1c 7.2%"],\n'
            '        "evaluate": ["history of diabetes reviewed"],\n'
            '        "assess": ["diabetes stable"],\n'
            '        "treat": ["metformin 1000mg BID continued"]\n'
            "      },\n"
            '      "specificity_choice": {\n'
            '        "chosen_over": ["E11.65"],\n'
            '        "why": "No documented complications"\n'
            "      },\n"
            '      "confidence": 0.92,\n'
            '      "reasoning": "Note explicitly documents Type 2 DM under assessment with labs and treatment."\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "```\n"
            "Return ONLY valid JSON.  No markdown fences, no commentary."
        )

    @staticmethod
    def _build_user_prompt(
        note_text: str,
        candidate_icd_codes: list[str],
        candidate_hcc_codes: list[str] | None = None,
    ) -> str:
        codes_str = ", ".join(candidate_icd_codes)
        hcc_str = (
            ", ".join(candidate_hcc_codes) if candidate_hcc_codes else "none"
        )
        return (
            f"## Clinical Note\n\n{note_text}\n\n"
            f"## Candidate ICD-10-CM Codes\n{codes_str}\n\n"
            f"## Candidate HCC Codes (for context)\n{hcc_str}\n\n"
            "Verify each candidate ICD-10-CM code against the note.  "
            "Return the strict JSON described in the system prompt."
        )

    # ── OpenAI call with exponential backoff ─────────────────────

    def _call_with_retry(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> dict[str, Any]:
        """Call the OpenAI ChatCompletion API with retry + backoff."""
        last_exc: Exception | None = None
        backoff = _INITIAL_BACKOFF_S

        for attempt in range(1, _MAX_RETRIES + 1):
            t0 = time.perf_counter()
            try:
                completion = self._client.chat.completions.create(
                    model=self._model,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                )
                elapsed = time.perf_counter() - t0
                raw_text = completion.choices[0].message.content
                logger.info(
                    "OpenAI call succeeded  attempt=%d  elapsed=%.2fs  "
                    "prompt_tokens=%s  completion_tokens=%s",
                    attempt,
                    elapsed,
                    getattr(completion.usage, "prompt_tokens", "?"),
                    getattr(completion.usage, "completion_tokens", "?"),
                )
                return json.loads(raw_text)

            except (APIError, APIConnectionError, RateLimitError) as exc:
                elapsed = time.perf_counter() - t0
                last_exc = exc
                logger.warning(
                    "OpenAI call failed  attempt=%d/%d  elapsed=%.2fs  "
                    "error=%s — retrying in %.1fs",
                    attempt,
                    _MAX_RETRIES,
                    elapsed,
                    exc,
                    backoff,
                )
                time.sleep(backoff)
                backoff *= 2.0

        raise RuntimeError(
            f"OpenAI call failed after {_MAX_RETRIES} attempts"
        ) from last_exc

    # ── response parsing ─────────────────────────────────────────

    @staticmethod
    def _parse_response(raw_json: dict[str, Any]) -> LLMVerifierResponse:
        """Parse the raw JSON dict into a validated LLMVerifierResponse."""
        verified_codes: list[LLMVerifiedICD] = []

        for entry in raw_json.get("verified_codes", []):
            evidence_spans = [
                EvidenceSpan(
                    start=span.get("start", 0),
                    end=span.get("end", 0),
                    text=span.get("text", ""),
                    section=span.get("section", ""),
                )
                for span in entry.get("evidence_spans", [])
            ]

            meat_raw = entry.get("meat", {})
            meat = MEATEvidence(
                monitor=meat_raw.get("monitor", []),
                evaluate=meat_raw.get("evaluate", []),
                assess=meat_raw.get("assess", []),
                treat=meat_raw.get("treat", []),
            )

            spec_raw = entry.get("specificity_choice", {})
            specificity = SpecificityChoice(
                chosen_over=spec_raw.get("chosen_over", []),
                why=spec_raw.get("why", ""),
            )

            confidence = entry.get("confidence", 0.0)
            # Clamp confidence to [0.0, 1.0]
            confidence = max(0.0, min(1.0, float(confidence)))

            verified_codes.append(
                LLMVerifiedICD(
                    code=entry.get("code", ""),
                    description=entry.get("description", ""),
                    supported=bool(entry.get("supported", False)),
                    evidence_spans=evidence_spans,
                    meat=meat,
                    specificity_choice=specificity,
                    confidence=confidence,
                    reasoning=entry.get("reasoning", ""),
                )
            )

        return LLMVerifierResponse(verified_codes=verified_codes)

    # ── hashing ──────────────────────────────────────────────────

    @staticmethod
    def _compute_note_hash(
        note_text: str,
        candidates: list[str],
    ) -> str:
        """Deterministic SHA-256 of the note text and sorted candidate list."""
        canonical = json.dumps(
            {"note_text": note_text, "candidates": sorted(candidates)},
            sort_keys=True,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
