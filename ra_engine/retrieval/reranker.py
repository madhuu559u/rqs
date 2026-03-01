"""Multi-stage reranking pipeline for ICD-10 candidate retrieval.

Enhances the base TF-IDF shortlist with two additional reranking stages:

**Stage 1** (upstream): TF-IDF shortlist produces K=200 candidates.
    Already handled by :class:`~ra_engine.retrieval.index.ICDIndex`.

**Stage 2**: Embedding-based rerank narrows to K=50 using semantic
    similarity between the clinical note and ICD descriptions.
    Backend priority:
    1. Local ``sentence-transformers`` (``all-MiniLM-L6-v2``) -- fastest,
       no network call, HIPAA-friendly.
    2. OpenAI ``text-embedding-3-small`` -- if ``OPENAI_API_KEY`` is set.
    3. Passthrough (keep TF-IDF scores) -- if neither backend is available.

**Stage 3**: Section-aware scoring reranks to K=10 by boosting candidates
    whose descriptions appear in high-value note sections (Assessment/Plan,
    Impression, Problem List, etc.).

All stages are deterministic for the same inputs: random seeds are fixed
where applicable.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
from dataclasses import replace
from typing import Optional

from ra_engine.retrieval.candidate_gen import CandidateICD

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Default candidate counts at each stage boundary.
_STAGE2_TOP_K: int = 50
_STAGE3_TOP_K: int = 10

# Random seed for deterministic embedding models.
_RANDOM_SEED: int = 42

# Sentence-transformer model name used when the library is available.
_LOCAL_MODEL_NAME: str = "all-MiniLM-L6-v2"

# OpenAI embedding model used as fallback.
_OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"

# Maximum number of texts per OpenAI embedding API call.
_OPENAI_BATCH_SIZE: int = 2048

# Maximum input token proxy: truncate texts to this character count before
# embedding (both local and OpenAI models).
_MAX_TEXT_CHARS: int = 512

# ---------------------------------------------------------------------------
# Section detection and boost configuration
# ---------------------------------------------------------------------------

# Section header patterns and their associated scoring boosts.
# Higher boost = more clinically meaningful for diagnosis coding.
_SECTION_BOOSTS: dict[str, float] = {
    "assessment and plan": 1.50,
    "assessment/plan": 1.50,
    "assessment": 1.50,
    "a/p": 1.50,
    "plan": 1.45,
    "impression": 1.40,
    "impression and plan": 1.40,
    "diagnoses": 1.40,
    "discharge diagnoses": 1.40,
    "discharge diagnosis": 1.40,
    "principal diagnosis": 1.40,
    "active problems": 1.35,
    "problem list": 1.35,
    "hospital course": 1.20,
    "history of present illness": 1.20,
    "hpi": 1.20,
    "chief complaint": 1.15,
    "cc": 1.15,
    "past medical history": 1.10,
    "pmh": 1.10,
    "medical history": 1.10,
    "medications": 0.95,
    "review of systems": 0.90,
    "ros": 0.90,
    "physical exam": 0.85,
    "pe": 0.85,
    "vitals": 0.80,
    "labs": 0.80,
    "laboratory": 0.80,
    "social history": 0.75,
    "family history": 0.70,
}

# Pre-compiled regex patterns for splitting note text into sections.
# Each pattern captures the section header text.
_SECTION_HEADER_RE = re.compile(
    r"(?:^|\n)\s*("
    + "|".join(re.escape(s) for s in sorted(_SECTION_BOOSTS.keys(), key=len, reverse=True))
    + r")\s*[:\-\n]",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Embedding backend detection (module-level, runs once at import)
# ---------------------------------------------------------------------------

_SENTENCE_TRANSFORMERS_AVAILABLE: bool = False
try:
    import sentence_transformers  # noqa: F401

    _SENTENCE_TRANSFORMERS_AVAILABLE = True
    logger.debug("sentence-transformers is available; will use local embeddings.")
except ImportError:
    logger.debug("sentence-transformers not installed; will try OpenAI embeddings.")


class CandidateReranker:
    """Multi-stage reranker for ICD-10 candidate lists.

    Parameters
    ----------
    openai_api_key : str | None
        Optional OpenAI API key.  If *None*, the constructor reads
        ``OPENAI_API_KEY`` from the environment.  Only used when
        ``sentence-transformers`` is not installed.

    Examples
    --------
    >>> from ra_engine.retrieval.reranker import CandidateReranker
    >>> reranker = CandidateReranker()
    >>> reranked = reranker.rerank(candidates, note_text, top_k=10)
    """

    def __init__(self, openai_api_key: str | None = None) -> None:
        self._openai_api_key: str | None = openai_api_key or os.environ.get(
            "OPENAI_API_KEY"
        )
        self._local_model = None
        self._embedding_backend: str = "tfidf"  # default fallback

        # Determine the best available embedding backend.
        if _SENTENCE_TRANSFORMERS_AVAILABLE:
            self._init_local_model()
        elif self._openai_api_key:
            self._embedding_backend = "openai"
            logger.info(
                "Reranker will use OpenAI %s for Stage-2 embeddings.",
                _OPENAI_EMBEDDING_MODEL,
            )
        else:
            logger.info(
                "No embedding backend available (no sentence-transformers, "
                "no OPENAI_API_KEY).  Stage-2 reranking will pass through "
                "TF-IDF scores unchanged."
            )

    # ------------------------------------------------------------------
    # Local model initialization (lazy, one-time)
    # ------------------------------------------------------------------

    def _init_local_model(self) -> None:
        """Load the sentence-transformers model with a fixed seed."""
        try:
            import torch
            torch.manual_seed(_RANDOM_SEED)

            from sentence_transformers import SentenceTransformer

            self._local_model = SentenceTransformer(_LOCAL_MODEL_NAME)
            self._embedding_backend = "local"
            logger.info(
                "Reranker loaded local model '%s' for Stage-2 embeddings.",
                _LOCAL_MODEL_NAME,
            )
        except Exception:
            logger.warning(
                "Failed to load sentence-transformers model '%s'; "
                "falling back to next backend.",
                _LOCAL_MODEL_NAME,
                exc_info=True,
            )
            # Try OpenAI as fallback
            if self._openai_api_key:
                self._embedding_backend = "openai"
                logger.info("Falling back to OpenAI embeddings.")
            else:
                self._embedding_backend = "tfidf"
                logger.info("Falling back to TF-IDF passthrough.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def rerank(
        self,
        candidates: list[CandidateICD],
        note_text: str,
        top_k: int = _STAGE3_TOP_K,
    ) -> list[CandidateICD]:
        """Rerank candidates through Stage-2 (embeddings) and Stage-3 (sections).

        Parameters
        ----------
        candidates : list[CandidateICD]
            Candidates from Stage-1 (TF-IDF shortlist), typically K=200.
        note_text : str
            The full clinical note text.
        top_k : int
            Number of final candidates to return after Stage-3.  Default 10.

        Returns
        -------
        list[CandidateICD]
            Reranked candidates, length <= *top_k*.  Each candidate's
            ``relevance_score`` is updated to reflect the combined
            reranking signal.
        """
        if not candidates:
            logger.debug("rerank() called with empty candidate list; returning [].")
            return []

        logger.info(
            "Reranker starting: %d input candidates, top_k=%d, backend=%s.",
            len(candidates),
            top_k,
            self._embedding_backend,
        )

        # Stage 2: Embedding rerank -> narrow to _STAGE2_TOP_K
        stage2_k = min(_STAGE2_TOP_K, len(candidates))
        stage2_results = self._stage2_embedding_rerank(
            candidates, note_text, top_k=stage2_k
        )
        logger.info(
            "Stage-2 complete: %d -> %d candidates.", len(candidates), len(stage2_results)
        )

        # Stage 3: Section-aware scoring -> narrow to final top_k
        stage3_results = self._stage3_section_rerank(
            stage2_results, note_text, top_k=top_k
        )
        logger.info(
            "Stage-3 complete: %d -> %d candidates.", len(stage2_results), len(stage3_results)
        )

        return stage3_results

    # ------------------------------------------------------------------
    # Stage 2: Embedding-based rerank
    # ------------------------------------------------------------------

    def _stage2_embedding_rerank(
        self,
        candidates: list[CandidateICD],
        note_text: str,
        top_k: int = _STAGE2_TOP_K,
    ) -> list[CandidateICD]:
        """Rerank candidates by semantic similarity to the note.

        If no embedding backend is available, returns candidates sorted by
        their existing ``relevance_score`` (TF-IDF passthrough).
        """
        if self._embedding_backend == "tfidf":
            # Passthrough: just sort by existing score and truncate.
            logger.debug("Stage-2: TF-IDF passthrough (no embedding backend).")
            sorted_candidates = sorted(
                candidates,
                key=lambda c: (-c.relevance_score, c.icd_code),
            )
            return sorted_candidates[:top_k]

        # Build texts to embed: the note (query) + each candidate description.
        note_truncated = note_text[:_MAX_TEXT_CHARS]
        candidate_texts = [
            self._build_candidate_text(c) for c in candidates
        ]

        # Embed everything in a single batch: [note, cand_0, cand_1, ...]
        all_texts = [note_truncated] + candidate_texts
        try:
            all_embeddings = self._embed_texts(all_texts)
        except Exception:
            logger.warning(
                "Stage-2 embedding failed; falling back to TF-IDF passthrough.",
                exc_info=True,
            )
            sorted_candidates = sorted(
                candidates,
                key=lambda c: (-c.relevance_score, c.icd_code),
            )
            return sorted_candidates[:top_k]

        note_embedding = all_embeddings[0]
        candidate_embeddings = all_embeddings[1:]

        # Score each candidate: blend semantic similarity with original TF-IDF.
        scored: list[tuple[float, CandidateICD]] = []
        for i, cand in enumerate(candidates):
            semantic_sim = self._cosine_similarity(note_embedding, candidate_embeddings[i])
            # Blend: 60% semantic similarity, 40% original TF-IDF relevance.
            blended_score = 0.6 * semantic_sim + 0.4 * cand.relevance_score
            updated = replace(cand, relevance_score=round(blended_score, 6))
            scored.append((blended_score, updated))

        # Sort descending by blended score, then by ICD code for determinism.
        scored.sort(key=lambda t: (-t[0], t[1].icd_code))

        return [item[1] for item in scored[:top_k]]

    @staticmethod
    def _build_candidate_text(candidate: CandidateICD) -> str:
        """Build a searchable text string from a candidate for embedding.

        Combines the ICD code, description, and source HCC to give the
        embedding model maximum context.
        """
        parts = []
        if candidate.icd_code:
            parts.append(candidate.icd_code)
        if candidate.description:
            parts.append(candidate.description)
        if candidate.source_hcc:
            parts.append(candidate.source_hcc)
        text = " ".join(parts)
        return text[:_MAX_TEXT_CHARS]

    # ------------------------------------------------------------------
    # Stage 3: Section-aware scoring
    # ------------------------------------------------------------------

    def _stage3_section_rerank(
        self,
        candidates: list[CandidateICD],
        note_text: str,
        top_k: int = _STAGE3_TOP_K,
    ) -> list[CandidateICD]:
        """Apply section-aware boosts and select the final top-K.

        For each candidate, checks whether its ICD description or code
        appears in high-value sections of the clinical note (e.g.,
        Assessment/Plan).  Candidates found in clinically significant
        sections receive a multiplicative boost.
        """
        sections = self._parse_sections(note_text)

        if not sections:
            logger.debug(
                "Stage-3: No sections detected; scoring without section boosts."
            )
            # No sections found: rank by current score only.
            sorted_candidates = sorted(
                candidates,
                key=lambda c: (-c.relevance_score, c.icd_code),
            )
            return [
                replace(c, relevance_score=round(c.relevance_score, 6))
                for c in sorted_candidates[:top_k]
            ]

        scored: list[tuple[float, CandidateICD]] = []
        for cand in candidates:
            section_boost = self._compute_section_boost(cand, sections)
            boosted_score = cand.relevance_score * section_boost
            # Clamp to [0, 1]
            boosted_score = max(0.0, min(1.0, boosted_score))
            updated = replace(cand, relevance_score=round(boosted_score, 6))
            scored.append((boosted_score, updated))

        scored.sort(key=lambda t: (-t[0], t[1].icd_code))

        result = [item[1] for item in scored[:top_k]]

        if logger.isEnabledFor(logging.DEBUG):
            for r in result:
                logger.debug(
                    "  Final candidate: %s  score=%.4f  desc=%s",
                    r.icd_code,
                    r.relevance_score,
                    r.description[:60],
                )

        return result

    def _parse_sections(self, note_text: str) -> list[tuple[str, str, float]]:
        """Split clinical note into labelled sections.

        Returns
        -------
        list[tuple[str, str, float]]
            ``[(section_name, section_text, boost), ...]`` where *boost*
            is the corresponding value from :data:`_SECTION_BOOSTS`.
            Sections are returned in document order.
        """
        matches = list(_SECTION_HEADER_RE.finditer(note_text))
        if not matches:
            return []

        sections: list[tuple[str, str, float]] = []
        for i, match in enumerate(matches):
            header = match.group(1).strip().lower()
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(note_text)
            section_text = note_text[start:end]
            boost = _SECTION_BOOSTS.get(header, 1.0)
            sections.append((header, section_text, boost))

        logger.debug(
            "Parsed %d sections: %s",
            len(sections),
            [s[0] for s in sections],
        )
        return sections

    def _compute_section_boost(
        self,
        candidate: CandidateICD,
        sections: list[tuple[str, str, float]],
    ) -> float:
        """Compute a section-aware boost factor for a single candidate.

        Searches for the candidate's description keywords across all
        detected note sections.  The boost is the maximum section boost
        among sections that mention the candidate, or 1.0 if no section
        mentions the candidate.

        The matching is fuzzy: it checks whether any significant keyword
        (length >= 4) from the ICD description appears in the section text.
        """
        if not candidate.description:
            return 1.0

        # Extract significant keywords from the description.
        desc_lower = candidate.description.lower()
        keywords = [
            w
            for w in re.findall(r"[a-z]+", desc_lower)
            if len(w) >= 4
        ]

        if not keywords:
            return 1.0

        best_boost = 1.0
        for _section_name, section_text, boost in sections:
            section_lower = section_text.lower()
            # Count how many keywords appear in this section.
            hits = sum(1 for kw in keywords if kw in section_lower)
            # Require at least 1 keyword hit to apply the boost, and scale
            # by the fraction of keywords found (partial match).
            if hits > 0:
                hit_fraction = hits / len(keywords)
                # Scale the boost: full boost at 100% hit rate, linearly
                # interpolated down to 1.0 at 0%.
                effective_boost = 1.0 + (boost - 1.0) * hit_fraction
                if effective_boost > best_boost:
                    best_boost = effective_boost

        return best_boost

    # ------------------------------------------------------------------
    # Embedding backends
    # ------------------------------------------------------------------

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts using the best available backend.

        Parameters
        ----------
        texts : list[str]
            Texts to embed.  Each is truncated to :data:`_MAX_TEXT_CHARS`.

        Returns
        -------
        list[list[float]]
            One embedding vector per input text.

        Raises
        ------
        RuntimeError
            If no embedding backend is available (should not happen if
            ``_embedding_backend`` is checked first).
        """
        # Truncate for safety.
        texts = [t[:_MAX_TEXT_CHARS] for t in texts]

        if self._embedding_backend == "local":
            return self._embed_local(texts)
        elif self._embedding_backend == "openai":
            return self._embed_openai(texts)
        else:
            raise RuntimeError(
                "No embedding backend available.  This method should not be "
                "called when _embedding_backend == 'tfidf'."
            )

    def _embed_local(self, texts: list[str]) -> list[list[float]]:
        """Embed texts using the local sentence-transformers model.

        Returns deterministic results by setting the random seed before
        each call.
        """
        import torch
        torch.manual_seed(_RANDOM_SEED)

        if self._local_model is None:
            raise RuntimeError("Local embedding model not initialized.")

        # sentence-transformers returns numpy arrays; convert to plain lists.
        embeddings = self._local_model.encode(
            texts,
            batch_size=64,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return [emb.tolist() for emb in embeddings]

    def _embed_openai(self, texts: list[str]) -> list[list[float]]:
        """Embed texts using the OpenAI embeddings API.

        Batches requests to stay within API limits.  Results are
        deterministic for the same inputs (OpenAI embeddings are
        deterministic by design for a fixed model).
        """
        if not self._openai_api_key:
            raise RuntimeError("OpenAI API key is not set.")

        try:
            from openai import OpenAI
        except ImportError:
            raise RuntimeError(
                "openai package is required for OpenAI embeddings.  "
                "Install it with: pip install openai"
            )

        client = OpenAI(api_key=self._openai_api_key)

        all_embeddings: list[list[float]] = []

        # Process in batches.
        for batch_start in range(0, len(texts), _OPENAI_BATCH_SIZE):
            batch = texts[batch_start : batch_start + _OPENAI_BATCH_SIZE]
            logger.debug(
                "OpenAI embedding batch: %d texts (offset %d).",
                len(batch),
                batch_start,
            )

            response = client.embeddings.create(
                input=batch,
                model=_OPENAI_EMBEDDING_MODEL,
            )

            # The API returns embeddings in the same order as input.
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)

        logger.info(
            "OpenAI embeddings complete: %d texts, model=%s.",
            len(texts),
            _OPENAI_EMBEDDING_MODEL,
        )

        return all_embeddings

    # ------------------------------------------------------------------
    # Similarity computation
    # ------------------------------------------------------------------

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        """Compute cosine similarity between two vectors.

        Parameters
        ----------
        a, b : list[float]
            Embedding vectors of equal length.

        Returns
        -------
        float
            Cosine similarity in [-1, 1].  Returns 0.0 for zero-norm
            vectors.
        """
        if len(a) != len(b):
            raise ValueError(
                f"Vector length mismatch: len(a)={len(a)}, len(b)={len(b)}"
            )

        dot = 0.0
        norm_a = 0.0
        norm_b = 0.0
        for ai, bi in zip(a, b):
            dot += ai * bi
            norm_a += ai * ai
            norm_b += bi * bi

        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0

        return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    @property
    def embedding_backend(self) -> str:
        """Return the name of the active embedding backend.

        One of ``"local"``, ``"openai"``, or ``"tfidf"``.
        """
        return self._embedding_backend

    def __repr__(self) -> str:
        return (
            f"CandidateReranker("
            f"backend={self._embedding_backend!r}, "
            f"local_model={_LOCAL_MODEL_NAME if self._local_model else None!r})"
        )
