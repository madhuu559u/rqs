"""
Transformer-based multi-label HCC predictor (115 payable V28 HCCs).

Architecture:
  1. SectionAwareTokenizer splits long clinical notes into overlapping chunks,
     preferring section boundaries.
  2. Bio_ClinicalBERT encodes each chunk independently.
  3. ChunkAttentionPooler performs learnable attention-weighted pooling across
     chunk [CLS] representations.
  4. A classification head maps the pooled vector to 115 HCC logits.

Usage:
    model = HCCPredictor()
    predictions = model.predict(["Patient has type 2 diabetes with ..."])
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerBase

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Common clinical section headers (case-insensitive patterns)
# ---------------------------------------------------------------------------
_SECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("chief_complaint", re.compile(r"(?i)^(?:chief\s+complaint|cc)\s*[:.]")),
    ("hpi", re.compile(r"(?i)^(?:history\s+of\s+present\s+illness|hpi)\s*[:.]")),
    ("pmh", re.compile(r"(?i)^(?:past\s+medical\s+history|pmh)\s*[:.]")),
    ("medications", re.compile(r"(?i)^(?:medications?|current\s+medications?|med(?:s)?)\s*[:.]")),
    ("allergies", re.compile(r"(?i)^(?:allergies|allergy)\s*[:.]")),
    ("family_history", re.compile(r"(?i)^(?:family\s+history|fh|fhx)\s*[:.]")),
    ("social_history", re.compile(r"(?i)^(?:social\s+history|sh|shx)\s*[:.]")),
    ("ros", re.compile(r"(?i)^(?:review\s+of\s+systems|ros)\s*[:.]")),
    ("physical_exam", re.compile(r"(?i)^(?:physical\s+exam(?:ination)?|pe)\s*[:.]")),
    ("vitals", re.compile(r"(?i)^(?:vital\s+signs?|vitals?)\s*[:.]")),
    ("labs", re.compile(r"(?i)^(?:lab(?:oratory)?\s+(?:results?|data)|labs?)\s*[:.]")),
    ("imaging", re.compile(r"(?i)^(?:imaging|radiology|radiological)\s*[:.]")),
    ("assessment", re.compile(r"(?i)^(?:assessment(?:\s+and\s+plan)?|a\s*[/&]\s*p)\s*[:.]")),
    ("plan", re.compile(r"(?i)^(?:plan)\s*[:.]")),
    ("discharge_diagnosis", re.compile(r"(?i)^(?:discharge\s+diagnos[ei]s)\s*[:.]")),
    ("hospital_course", re.compile(r"(?i)^(?:hospital\s+course)\s*[:.]")),
    ("procedures", re.compile(r"(?i)^(?:procedures?|operations?)\s*[:.]")),
    ("impression", re.compile(r"(?i)^(?:impression)\s*[:.]")),
]


# ---------------------------------------------------------------------------
# SectionAwareTokenizer
# ---------------------------------------------------------------------------
@dataclass
class SectionSpan:
    """A detected section within a clinical note."""
    name: str
    start: int
    end: int


class SectionAwareTokenizer:
    """Tokenize long clinical texts into overlapping chunks, preferring
    section boundaries as split points.

    Parameters
    ----------
    tokenizer : PreTrainedTokenizerBase
        A HuggingFace tokenizer.
    chunk_size : int
        Maximum tokens per chunk (including special tokens).
    chunk_overlap : int
        Number of overlapping tokens between consecutive chunks.
    max_chunks : int
        Hard cap on the number of chunks per document.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        max_chunks: int = 8,
    ) -> None:
        self.tokenizer = tokenizer
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_chunks = max_chunks
        # Reserve 2 tokens for [CLS] and [SEP].
        self._effective_size = chunk_size - 2

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def tokenize(self, text: str) -> dict[str, torch.Tensor]:
        """Tokenize *text* into padded, chunked tensors.

        Returns
        -------
        dict with keys:
            input_ids : Tensor of shape (num_chunks, chunk_size)
            attention_mask : Tensor of shape (num_chunks, chunk_size)
            num_chunks : int  (actual number of non-padding chunks)
        """
        if not text or not text.strip():
            # Return a single empty-ish chunk so downstream shapes are valid.
            return self._empty_chunk_output()

        # Full tokenization without special tokens; we add them per-chunk.
        encoded = self.tokenizer.encode(text, add_special_tokens=False)
        if len(encoded) == 0:
            return self._empty_chunk_output()

        sections = self._detect_sections(text)
        section_token_boundaries = self._map_sections_to_token_offsets(text, encoded, sections)

        chunks = self._split_into_chunks(encoded, section_token_boundaries)
        chunks = chunks[: self.max_chunks]
        num_real_chunks = len(chunks)

        # Wrap each chunk with [CLS] ... [SEP] and pad.
        cls_id = self.tokenizer.cls_token_id or self.tokenizer.bos_token_id or 101
        sep_id = self.tokenizer.sep_token_id or self.tokenizer.eos_token_id or 102
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

        input_ids_list: list[list[int]] = []
        attention_mask_list: list[list[int]] = []

        for chunk_ids in chunks:
            ids = [cls_id] + chunk_ids[: self._effective_size] + [sep_id]
            mask = [1] * len(ids)
            # Pad to chunk_size.
            pad_len = self.chunk_size - len(ids)
            if pad_len > 0:
                ids += [pad_id] * pad_len
                mask += [0] * pad_len
            input_ids_list.append(ids)
            attention_mask_list.append(mask)

        return {
            "input_ids": torch.tensor(input_ids_list, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask_list, dtype=torch.long),
            "num_chunks": num_real_chunks,
        }

    # ------------------------------------------------------------------
    # Section detection
    # ------------------------------------------------------------------
    def _detect_sections(self, text: str) -> list[SectionSpan]:
        """Detect clinical note sections by matching header patterns.

        Returns a list of SectionSpan sorted by start offset.
        """
        sections: list[SectionSpan] = []
        for line_start, line in _iter_lines_with_offsets(text):
            stripped = line.strip()
            if not stripped:
                continue
            for sec_name, pattern in _SECTION_PATTERNS:
                if pattern.match(stripped):
                    sections.append(SectionSpan(name=sec_name, start=line_start, end=-1))
                    break

        # Fill in end offsets: each section ends where the next begins.
        for i in range(len(sections) - 1):
            sections[i].end = sections[i + 1].start
        if sections:
            sections[-1].end = len(text)
        return sections

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _map_sections_to_token_offsets(
        self,
        text: str,
        token_ids: list[int],
        sections: list[SectionSpan],
    ) -> list[int]:
        """Map character-level section boundaries to approximate token offsets.

        Returns a sorted list of token indices that are preferred split points.
        """
        if not sections:
            return []

        # Build a rough char->token mapping via cumulative decoded lengths.
        # This is an approximation but good enough for choosing split points.
        boundaries: list[int] = []
        char_cursor = 0
        decoded_lens: list[int] = []
        for tid in token_ids:
            decoded = self.tokenizer.decode([tid])
            decoded_lens.append(len(decoded))

        cumulative = 0
        char_to_tok: list[tuple[int, int]] = []  # (char_end, token_idx)
        for idx, dlen in enumerate(decoded_lens):
            cumulative += dlen
            char_to_tok.append((cumulative, idx))

        for section in sections:
            target_char = section.start
            # Binary-ish search for the token index closest to target_char.
            best_tok = 0
            for char_end, tok_idx in char_to_tok:
                if char_end <= target_char:
                    best_tok = tok_idx + 1
                else:
                    break
            if 0 < best_tok < len(token_ids):
                boundaries.append(best_tok)

        return sorted(set(boundaries))

    def _split_into_chunks(
        self,
        token_ids: list[int],
        preferred_splits: list[int],
    ) -> list[list[int]]:
        """Split *token_ids* into chunks of at most _effective_size tokens,
        preferring *preferred_splits* as break points.
        """
        total = len(token_ids)
        if total <= self._effective_size:
            return [token_ids]

        stride = self._effective_size - self.chunk_overlap
        if stride <= 0:
            stride = max(1, self._effective_size // 2)

        chunks: list[list[int]] = []
        pos = 0
        while pos < total and len(chunks) < self.max_chunks:
            end = min(pos + self._effective_size, total)

            # Try to snap *end* to a nearby preferred split point.
            if end < total:
                end = self._snap_to_boundary(end, preferred_splits, tolerance=64)

            chunks.append(token_ids[pos:end])

            if end >= total:
                break

            # Next start: end minus overlap.
            pos = max(pos + 1, end - self.chunk_overlap)

        return chunks

    @staticmethod
    def _snap_to_boundary(pos: int, boundaries: list[int], tolerance: int = 64) -> int:
        """If a preferred boundary is within *tolerance* tokens of *pos*,
        snap to it.  Otherwise return *pos* unchanged.
        """
        best = pos
        best_dist = tolerance + 1
        for b in boundaries:
            dist = abs(b - pos)
            if dist < best_dist:
                best_dist = dist
                best = b
        return best

    def _empty_chunk_output(self) -> dict[str, Any]:
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        cls_id = self.tokenizer.cls_token_id or 101
        sep_id = self.tokenizer.sep_token_id or 102
        ids = [cls_id, sep_id] + [pad_id] * (self.chunk_size - 2)
        mask = [1, 1] + [0] * (self.chunk_size - 2)
        return {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.tensor([mask], dtype=torch.long),
            "num_chunks": 1,
        }


def _iter_lines_with_offsets(text: str):
    """Yield (char_offset, line_text) for every line in *text*."""
    start = 0
    for line in text.split("\n"):
        yield start, line
        start += len(line) + 1  # +1 for the newline


# ---------------------------------------------------------------------------
# ChunkAttentionPooler
# ---------------------------------------------------------------------------
class ChunkAttentionPooler(nn.Module):
    """Learnable attention-weighted pooling over chunk representations.

    Given a tensor of shape ``(batch, num_chunks, hidden_dim)``, produces
    a single vector per sample of shape ``(batch, hidden_dim)`` by computing
    normalised attention weights over the chunk dimension.

    Parameters
    ----------
    hidden_dim : int
        Dimensionality of the chunk representations.
    """

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.query = nn.Linear(hidden_dim, 1, bias=False)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        chunk_reps: torch.Tensor,
        chunk_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        chunk_reps : (batch, num_chunks, hidden_dim)
        chunk_mask : (batch, num_chunks) — 1 for real chunks, 0 for padding.

        Returns
        -------
        pooled : (batch, hidden_dim)
        """
        chunk_reps = self.layer_norm(chunk_reps)

        # Attention scores: (batch, num_chunks, 1)
        scores = self.query(chunk_reps)

        if chunk_mask is not None:
            # Mask out padding chunks.
            mask_expanded = chunk_mask.unsqueeze(-1)  # (batch, num_chunks, 1)
            scores = scores.masked_fill(mask_expanded == 0, float("-inf"))

        weights = F.softmax(scores, dim=1)  # (batch, num_chunks, 1)
        pooled = (weights * chunk_reps).sum(dim=1)  # (batch, hidden_dim)
        return pooled


# ---------------------------------------------------------------------------
# HCCPredictor
# ---------------------------------------------------------------------------
class HCCPredictor(nn.Module):
    """Multi-label HCC prediction model built on a clinical transformer.

    The model encodes long clinical notes by:
      1. Chunking with section-aware overlap (via SectionAwareTokenizer).
      2. Encoding each chunk through a pretrained transformer.
      3. Attention-weighted pooling of chunk [CLS] embeddings.
      4. Projecting the pooled representation to 115 HCC logits.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier for the transformer backbone.
    num_labels : int
        Number of HCC output labels (default 115 payable V28 HCCs).
    chunk_size : int
        Maximum token length per chunk.
    chunk_overlap : int
        Token overlap between consecutive chunks.
    max_chunks : int
        Maximum number of chunks per document.
    dropout : float
        Dropout probability in the classification head.
    """

    _CONFIG_FILENAME = "hcc_predictor_config.json"
    _WEIGHTS_FILENAME = "hcc_predictor_weights.pt"
    _LABEL_MAPPING_FILENAME = "label_mapping.json"

    def __init__(
        self,
        model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
        num_labels: int = 115,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        max_chunks: int = 8,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()

        self.model_name = model_name
        self.num_labels = num_labels
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_chunks = max_chunks
        self.dropout_rate = dropout

        # Transformer backbone.
        logger.info("Loading transformer backbone: %s", model_name)
        self.encoder = AutoModel.from_pretrained(model_name)
        self.hidden_dim: int = self.encoder.config.hidden_size

        # Tokenizer + section-aware chunker.
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self.section_tokenizer = SectionAwareTokenizer(
            tokenizer=self._tokenizer,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            max_chunks=max_chunks,
        )

        # Chunk attention pooler.
        self.chunk_pooler = ChunkAttentionPooler(self.hidden_dim)

        # Classification head.
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, num_labels),
        )

        # Label mapping (populated by load_label_mapping or from_pretrained).
        self._label_mapping: dict[int, str] = {}

        logger.info(
            "HCCPredictor initialized: backbone=%s, labels=%d, chunks=%d x %d",
            model_name,
            num_labels,
            max_chunks,
            chunk_size,
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        chunk_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        input_ids : (batch, max_chunks, chunk_size) or (batch, seq_len)
        attention_mask : same shape as input_ids
        chunk_counts : (batch,) — number of real chunks per sample.
            If None, all chunks are treated as real.

        Returns
        -------
        logits : (batch, num_labels)
        """
        if input_ids.dim() == 2:
            # Single-chunk shortcut: treat as (batch, 1, seq_len).
            input_ids = input_ids.unsqueeze(1)
            attention_mask = attention_mask.unsqueeze(1)

        pooled = self._chunk_and_pool(input_ids, attention_mask, chunk_counts)
        logits = self.classifier(pooled)
        return logits

    # ------------------------------------------------------------------
    # Chunk encoding + attention pooling
    # ------------------------------------------------------------------
    def _chunk_and_pool(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        chunk_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode each chunk through the transformer, then pool with
        learnable attention.

        Parameters
        ----------
        input_ids : (batch, num_chunks, chunk_size)
        attention_mask : (batch, num_chunks, chunk_size)
        chunk_counts : (batch,)

        Returns
        -------
        pooled : (batch, hidden_dim)
        """
        batch_size, num_chunks, seq_len = input_ids.shape

        # Flatten to (batch * num_chunks, seq_len) for the encoder.
        flat_ids = input_ids.view(batch_size * num_chunks, seq_len)
        flat_mask = attention_mask.view(batch_size * num_chunks, seq_len)

        encoder_output = self.encoder(input_ids=flat_ids, attention_mask=flat_mask)
        # Use [CLS] token representation (first token).
        cls_reps = encoder_output.last_hidden_state[:, 0, :]  # (B*C, hidden)

        # Reshape to (batch, num_chunks, hidden_dim).
        cls_reps = cls_reps.view(batch_size, num_chunks, self.hidden_dim)

        # Build chunk mask from chunk_counts.
        if chunk_counts is not None:
            device = input_ids.device
            arange = torch.arange(num_chunks, device=device).unsqueeze(0)  # (1, C)
            chunk_mask = (arange < chunk_counts.unsqueeze(1)).float()  # (B, C)
        else:
            chunk_mask = None

        pooled = self.chunk_pooler(cls_reps, chunk_mask)
        return pooled

    # ------------------------------------------------------------------
    # Predict (high-level inference)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict(
        self,
        texts: list[str],
        threshold: float = 0.5,
    ) -> list[list[tuple[str, float]]]:
        """Run inference on raw clinical texts.

        Parameters
        ----------
        texts : list[str]
            Raw clinical note texts.
        threshold : float
            Classification threshold for sigmoid scores.

        Returns
        -------
        list[list[tuple[str, float]]]
            For each text, a list of (hcc_code, score) tuples for codes
            whose score exceeds *threshold*, sorted descending by score.
        """
        self.eval()
        device = next(self.parameters()).device

        all_results: list[list[tuple[str, float]]] = []

        for text in texts:
            tokenized = self.section_tokenizer.tokenize(text)
            ids = tokenized["input_ids"].unsqueeze(0).to(device)        # (1, C, S)
            mask = tokenized["attention_mask"].unsqueeze(0).to(device)   # (1, C, S)
            n_chunks = torch.tensor(
                [tokenized["num_chunks"]], dtype=torch.long, device=device
            )

            logits = self.forward(ids, mask, chunk_counts=n_chunks)  # (1, num_labels)
            scores = torch.sigmoid(logits).squeeze(0).cpu().numpy()      # (num_labels,)

            results: list[tuple[str, float]] = []
            for idx, score in enumerate(scores):
                if score >= threshold:
                    code = self._label_mapping.get(idx, f"HCC_{idx}")
                    results.append((code, float(score)))

            results.sort(key=lambda x: x[1], reverse=True)
            all_results.append(results)

        return all_results

    # ------------------------------------------------------------------
    # Label mapping
    # ------------------------------------------------------------------
    def load_label_mapping(self, path: str | Path) -> dict[int, str]:
        """Load an index-to-HCC-code mapping from a JSON file.

        The JSON should be ``{"0": "HCC1", "1": "HCC2", ...}`` or
        ``{"HCC1": 0, "HCC2": 1, ...}``.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Label mapping not found: {path}")

        with open(path, "r", encoding="utf-8") as fh:
            raw: dict = json.load(fh)

        # Normalise to int -> str.
        mapping: dict[int, str] = {}
        for k, v in raw.items():
            if isinstance(v, int):
                # Format: {"HCC1": 0, ...}
                mapping[v] = str(k)
            else:
                # Format: {"0": "HCC1", ...}
                mapping[int(k)] = str(v)

        self._label_mapping = mapping
        logger.info("Loaded label mapping with %d entries from %s", len(mapping), path)
        return mapping

    @property
    def label_mapping(self) -> dict[int, str]:
        return dict(self._label_mapping)

    @label_mapping.setter
    def label_mapping(self, mapping: dict[int, str]) -> None:
        self._label_mapping = dict(mapping)

    # ------------------------------------------------------------------
    # Checkpoint save / load
    # ------------------------------------------------------------------
    def save_pretrained(self, output_dir: str | Path) -> Path:
        """Save model weights, config, and label mapping to *output_dir*.

        Returns the output directory as a Path.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Config.
        config = {
            "model_name": self.model_name,
            "num_labels": self.num_labels,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "max_chunks": self.max_chunks,
            "dropout": self.dropout_rate,
            "hidden_dim": self.hidden_dim,
        }
        config_path = output_dir / self._CONFIG_FILENAME
        with open(config_path, "w", encoding="utf-8") as fh:
            json.dump(config, fh, indent=2)

        # Weights.
        weights_path = output_dir / self._WEIGHTS_FILENAME
        torch.save(self.state_dict(), weights_path)

        # Label mapping.
        if self._label_mapping:
            mapping_path = output_dir / self._LABEL_MAPPING_FILENAME
            serialisable = {str(k): v for k, v in self._label_mapping.items()}
            with open(mapping_path, "w", encoding="utf-8") as fh:
                json.dump(serialisable, fh, indent=2)

        logger.info("Model saved to %s", output_dir)
        return output_dir

    @classmethod
    def from_pretrained(cls, checkpoint_dir: str | Path) -> "HCCPredictor":
        """Load a previously saved HCCPredictor from *checkpoint_dir*.

        Parameters
        ----------
        checkpoint_dir : str | Path
            Directory containing ``hcc_predictor_config.json`` and
            ``hcc_predictor_weights.pt``.

        Returns
        -------
        HCCPredictor
            Model with loaded weights and (optionally) label mapping.
        """
        checkpoint_dir = Path(checkpoint_dir)
        config_path = checkpoint_dir / cls._CONFIG_FILENAME
        weights_path = checkpoint_dir / cls._WEIGHTS_FILENAME

        if not config_path.exists():
            raise FileNotFoundError(f"Config not found: {config_path}")
        if not weights_path.exists():
            raise FileNotFoundError(f"Weights not found: {weights_path}")

        with open(config_path, "r", encoding="utf-8") as fh:
            config = json.load(fh)

        model = cls(
            model_name=config["model_name"],
            num_labels=config["num_labels"],
            chunk_size=config["chunk_size"],
            chunk_overlap=config["chunk_overlap"],
            max_chunks=config["max_chunks"],
            dropout=config.get("dropout", 0.15),
        )

        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        logger.info("Loaded model weights from %s", weights_path)

        # Label mapping (optional).
        mapping_path = checkpoint_dir / cls._LABEL_MAPPING_FILENAME
        if mapping_path.exists():
            model.load_label_mapping(mapping_path)

        return model
