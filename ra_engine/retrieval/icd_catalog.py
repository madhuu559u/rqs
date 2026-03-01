"""Searchable ICD-10 catalog with CMS HCC mapping integration.

Loads ICD codes, descriptions, synonyms, and their mapped HCCs from
CMS reference CSVs.  Provides fast lookup by code, by HCC, and a
lightweight substring/keyword search suitable for candidate generation.
"""

from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class ICDCatalogEntry:
    """A single ICD-10-CM code with metadata."""

    code: str
    description: str = ""
    synonyms: list[str] = field(default_factory=list)
    mapped_hccs: list[str] = field(default_factory=list)
    search_text: str = ""

    def __post_init__(self) -> None:
        if not self.search_text:
            self._rebuild_search_text()

    def _rebuild_search_text(self) -> None:
        """Concatenate description + synonyms into a single lowered string."""
        parts = [self.description] + self.synonyms
        self.search_text = " ".join(p.lower() for p in parts if p)


class ICDCatalog:
    """In-memory ICD-10 catalog for fast code and keyword lookup.

    Usage
    -----
    >>> catalog = ICDCatalog()
    >>> catalog.load_from_csv("data/reference/v28_icd_to_hcc.csv",
    ...                       descriptions_path="data/reference/icd10_descriptions.csv")
    >>> entry = catalog.get_by_code("E11.65")
    >>> results = catalog.search("diabetes chronic kidney")
    """

    def __init__(self) -> None:
        # Primary store: normalized code -> entry
        self._entries: dict[str, ICDCatalogEntry] = {}
        # Reverse index: HCC code -> list of ICD codes
        self._hcc_to_icds: dict[str, list[str]] = {}

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load_from_csv(
        self,
        icd_to_hcc_path: str | Path,
        descriptions_path: Optional[str | Path] = None,
    ) -> None:
        """Populate the catalog from CMS reference CSVs.

        Parameters
        ----------
        icd_to_hcc_path : str | Path
            Path to ``v28_icd_to_hcc.csv`` with columns:
            ``icd10_code,cc_number,hcc_code,cc_label,is_payment_hcc``.
        descriptions_path : str | Path | None
            Optional path to ``icd10_descriptions.csv`` for richer
            descriptions, synonyms, and metadata.
        """
        icd_to_hcc_path = Path(icd_to_hcc_path)
        if not icd_to_hcc_path.exists():
            raise FileNotFoundError(f"ICD-to-HCC CSV not found: {icd_to_hcc_path}")

        # 1) Load descriptions if available
        desc_map: dict[str, dict] = {}
        if descriptions_path is not None:
            descriptions_path = Path(descriptions_path)
            if descriptions_path.exists():
                desc_map = self._load_descriptions(descriptions_path)
            else:
                logger.warning("Descriptions file not found: %s", descriptions_path)

        # 2) Load ICD-to-HCC mappings and build entries
        with open(icd_to_hcc_path, encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                raw_code = row["icd10_code"].strip()
                hcc_code = row["hcc_code"].strip().upper()
                cc_label = row.get("cc_label", "").strip()
                is_payment = row.get("is_payment_hcc", "0").strip()

                norm_code = self._normalize_code(raw_code)

                if norm_code not in self._entries:
                    # Pull richer description from desc_map if available
                    dotted = self._to_dotted(raw_code)
                    desc_info = desc_map.get(dotted, {})
                    description = (
                        desc_info.get("long_desc")
                        or desc_info.get("description")
                        or cc_label
                    )
                    synonyms: list[str] = []
                    short_desc = desc_info.get("short_desc", "")
                    if short_desc and short_desc != description:
                        synonyms.append(short_desc)

                    self._entries[norm_code] = ICDCatalogEntry(
                        code=norm_code,
                        description=description,
                        synonyms=synonyms,
                        mapped_hccs=[],
                    )

                entry = self._entries[norm_code]
                if hcc_code and hcc_code not in entry.mapped_hccs:
                    entry.mapped_hccs.append(hcc_code)

                # Reverse index
                if hcc_code:
                    self._hcc_to_icds.setdefault(hcc_code, [])
                    if norm_code not in self._hcc_to_icds[hcc_code]:
                        self._hcc_to_icds[hcc_code].append(norm_code)

        # Rebuild search text for all entries
        for entry in self._entries.values():
            entry._rebuild_search_text()

        logger.info(
            "ICDCatalog loaded: %d ICD codes mapping to %d HCCs.",
            len(self._entries),
            len(self._hcc_to_icds),
        )

    def _load_descriptions(self, path: Path) -> dict[str, dict]:
        """Load ``icd10_descriptions.csv`` into a dict keyed by dotted code."""
        desc_map: dict[str, dict] = {}
        with open(path, encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                code = row.get("icd10_code", "").strip()
                if code:
                    desc_map[code] = {
                        "short_desc": row.get("short_desc", "").strip(),
                        "long_desc": row.get("long_desc", "").strip(),
                        "description": row.get("description", "").strip(),
                    }
        return desc_map

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def add_entry(
        self,
        code: str,
        description: str = "",
        synonyms: Optional[list[str]] = None,
        mapped_hccs: Optional[list[str]] = None,
    ) -> ICDCatalogEntry:
        """Add or update an ICD catalog entry.

        Parameters
        ----------
        code : str
            ICD-10-CM code (dotted or undotted).
        description : str
            Human-readable description.
        synonyms : list[str] | None
            Alternative names / abbreviations.
        mapped_hccs : list[str] | None
            List of HCC codes this ICD maps to.

        Returns
        -------
        ICDCatalogEntry
        """
        norm_code = self._normalize_code(code)
        synonyms = synonyms or []
        mapped_hccs = [h.upper() for h in (mapped_hccs or [])]

        if norm_code in self._entries:
            entry = self._entries[norm_code]
            if description:
                entry.description = description
            entry.synonyms = list(set(entry.synonyms + synonyms))
            for hcc in mapped_hccs:
                if hcc not in entry.mapped_hccs:
                    entry.mapped_hccs.append(hcc)
            entry._rebuild_search_text()
        else:
            entry = ICDCatalogEntry(
                code=norm_code,
                description=description,
                synonyms=synonyms,
                mapped_hccs=mapped_hccs,
            )
            self._entries[norm_code] = entry

        # Update reverse index
        for hcc in entry.mapped_hccs:
            self._hcc_to_icds.setdefault(hcc, [])
            if norm_code not in self._hcc_to_icds[hcc]:
                self._hcc_to_icds[hcc].append(norm_code)

        return entry

    # ------------------------------------------------------------------
    # Lookups
    # ------------------------------------------------------------------

    def get_by_code(self, code: str) -> ICDCatalogEntry | None:
        """Look up a single ICD code (dotted or undotted).

        Parameters
        ----------
        code : str
            e.g. ``"E11.65"`` or ``"E1165"``.

        Returns
        -------
        ICDCatalogEntry | None
        """
        return self._entries.get(self._normalize_code(code))

    def get_by_hcc(self, hcc: str) -> list[ICDCatalogEntry]:
        """Return all ICD entries that map to the given HCC.

        Parameters
        ----------
        hcc : str
            HCC code such as ``"HCC37"`` or ``"37"``.

        Returns
        -------
        list[ICDCatalogEntry]
        """
        hcc_norm = hcc.strip().upper()
        if not hcc_norm.startswith("HCC"):
            hcc_norm = f"HCC{hcc_norm}"
        codes = self._hcc_to_icds.get(hcc_norm, [])
        return [self._entries[c] for c in codes if c in self._entries]

    def search(self, query: str, top_k: int = 10) -> list[ICDCatalogEntry]:
        """Simple keyword search across descriptions and synonyms.

        Scores each entry by the count of query tokens found in
        ``search_text``.  Useful as a fast fallback when the TF-IDF
        index is not available.

        Parameters
        ----------
        query : str
            Free-text search query.
        top_k : int
            Maximum results to return.

        Returns
        -------
        list[ICDCatalogEntry]
        """
        tokens = self._tokenize(query.lower())
        if not tokens:
            return []

        scored: list[tuple[ICDCatalogEntry, float]] = []
        for entry in self._entries.values():
            score = 0.0
            st = entry.search_text
            for tok in tokens:
                if tok in st:
                    score += 1.0
            if score > 0:
                scored.append((entry, score))

        scored.sort(key=lambda x: (-x[1], x[0].code))
        return [entry for entry, _ in scored[:top_k]]

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def size(self) -> int:
        """Number of ICD codes in the catalog."""
        return len(self._entries)

    @property
    def all_codes(self) -> list[str]:
        """All normalized ICD codes."""
        return list(self._entries.keys())

    def all_entries(self) -> list[ICDCatalogEntry]:
        """All catalog entries."""
        return list(self._entries.values())

    # ------------------------------------------------------------------
    # Normalization helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_code(code: str) -> str:
        """Strip dots and uppercase: ``E11.65`` -> ``E1165``."""
        return code.replace(".", "").replace(" ", "").upper()

    @staticmethod
    def _to_dotted(code: str) -> str:
        """Convert undotted ``E1165`` to dotted ``E11.65`` format.

        ICD-10-CM codes have a dot after the 3rd character when length > 3.
        """
        code = code.replace(".", "").replace(" ", "").upper()
        if len(code) > 3:
            return f"{code[:3]}.{code[3:]}"
        return code

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Split text into lowercase alpha-numeric tokens."""
        return re.findall(r"[a-z0-9]+", text.lower())

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return f"ICDCatalog(entries={len(self._entries)}, hccs={len(self._hcc_to_icds)})"
