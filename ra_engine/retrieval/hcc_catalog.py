"""HCC metadata catalog with coefficients, labels, and hierarchy info.

Consolidates data from ``v28_hcc_labels.json``, ``v28_coefficients.json``,
and ``v28_hcc_hierarchy.json`` into a single lookup structure so that
downstream components can quickly resolve any HCC to its full metadata.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class HCCCatalogEntry:
    """Complete metadata for a single HCC code."""

    code: str
    description: str = ""
    hierarchy_group: str = ""
    raf_weight: float = 0.0
    related_icds: list[str] = field(default_factory=list)


class HCCCatalog:
    """In-memory catalog of all CMS-HCC V28 codes with metadata.

    Usage
    -----
    >>> catalog = HCCCatalog()
    >>> catalog.load(
    ...     labels_path="data/reference/v28_hcc_labels.json",
    ...     coefficients_path="data/reference/v28_coefficients.json",
    ...     hierarchy_path="data/reference/v28_hcc_hierarchy.json",
    ... )
    >>> entry = catalog.get("HCC37")
    >>> payable = catalog.all_payable()
    """

    def __init__(self) -> None:
        # Primary store: normalized HCC code -> entry
        self._entries: dict[str, HCCCatalogEntry] = {}

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load(
        self,
        labels_path: str | Path,
        coefficients_path: str | Path,
        hierarchy_path: Optional[str | Path] = None,
        icd_to_hcc_path: Optional[str | Path] = None,
    ) -> None:
        """Load and merge HCC metadata from reference files.

        Parameters
        ----------
        labels_path : str | Path
            Path to ``v28_hcc_labels.json`` (``{"HCC1": "HIV/AIDS", ...}``).
        coefficients_path : str | Path
            Path to ``v28_coefficients.json``.
        hierarchy_path : str | Path | None
            Optional path to ``v28_hcc_hierarchy.json`` for group membership.
        icd_to_hcc_path : str | Path | None
            Optional path to ``v28_icd_to_hcc.csv`` for populating
            ``related_icds`` on each entry.
        """
        labels_path = Path(labels_path)
        coefficients_path = Path(coefficients_path)

        # 1) Labels
        labels = self._load_labels(labels_path)

        # 2) Coefficients
        coefficients = self._load_coefficients(coefficients_path)

        # 3) Hierarchy groups (optional)
        hierarchy_map: dict[str, str] = {}
        if hierarchy_path is not None:
            hierarchy_path = Path(hierarchy_path)
            if hierarchy_path.exists():
                hierarchy_map = self._load_hierarchy_map(hierarchy_path)

        # 4) ICD mapping (optional)
        hcc_to_icds: dict[str, list[str]] = {}
        if icd_to_hcc_path is not None:
            icd_to_hcc_path = Path(icd_to_hcc_path)
            if icd_to_hcc_path.exists():
                hcc_to_icds = self._load_icd_mapping(icd_to_hcc_path)

        # Merge into unified entries.  Use the union of all HCC codes
        # found across labels and coefficients.
        all_hccs = set(labels.keys()) | set(coefficients.keys())
        for hcc in sorted(all_hccs):
            hcc_norm = self._normalize(hcc)
            coeff_data = coefficients.get(hcc, {})

            self._entries[hcc_norm] = HCCCatalogEntry(
                code=hcc_norm,
                description=labels.get(hcc, coeff_data.get("description", "")),
                hierarchy_group=hierarchy_map.get(hcc_norm, ""),
                raf_weight=coeff_data.get("coefficient_community_nondual_aged", 0.0),
                related_icds=hcc_to_icds.get(hcc_norm, []),
            )

        logger.info("HCCCatalog loaded: %d HCC entries.", len(self._entries))

    # ------------------------------------------------------------------
    # File loaders
    # ------------------------------------------------------------------

    @staticmethod
    def _load_labels(path: Path) -> dict[str, str]:
        """Load ``v28_hcc_labels.json`` -> ``{HCC_code: description}``."""
        if not path.exists():
            raise FileNotFoundError(f"Labels file not found: {path}")
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    @staticmethod
    def _load_coefficients(path: Path) -> dict[str, dict]:
        """Load ``v28_coefficients.json`` -> ``{HCC_code: {...}}``."""
        if not path.exists():
            raise FileNotFoundError(f"Coefficients file not found: {path}")
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    @staticmethod
    def _load_hierarchy_map(path: Path) -> dict[str, str]:
        """Load hierarchy JSON and return ``{HCC_code: group_name}``."""
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        result: dict[str, str] = {}
        for group_name, group_data in raw.get("groups", {}).items():
            for hcc in group_data.get("ordered_hccs", []):
                hcc_norm = hcc.strip().upper()
                if not hcc_norm.startswith("HCC"):
                    hcc_norm = f"HCC{hcc_norm}"
                result[hcc_norm] = group_name
        return result

    @staticmethod
    def _load_icd_mapping(path: Path) -> dict[str, list[str]]:
        """Load ``v28_icd_to_hcc.csv`` and build ``{HCC: [ICD, ...]}``."""
        import csv

        hcc_to_icds: dict[str, list[str]] = {}
        with open(path, encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                icd = row["icd10_code"].strip().replace(".", "").upper()
                hcc = row["hcc_code"].strip().upper()
                if not hcc.startswith("HCC"):
                    hcc = f"HCC{hcc}"
                hcc_to_icds.setdefault(hcc, [])
                if icd not in hcc_to_icds[hcc]:
                    hcc_to_icds[hcc].append(icd)
        return hcc_to_icds

    # ------------------------------------------------------------------
    # Lookups
    # ------------------------------------------------------------------

    def get(self, hcc_code: str) -> HCCCatalogEntry | None:
        """Look up a single HCC code.

        Parameters
        ----------
        hcc_code : str
            e.g. ``"HCC37"`` or ``"37"``.

        Returns
        -------
        HCCCatalogEntry | None
        """
        return self._entries.get(self._normalize(hcc_code))

    def all_payable(self) -> list[HCCCatalogEntry]:
        """Return all HCC entries that have a non-zero RAF weight.

        CMS publishes coefficients only for payment HCCs so a positive
        weight is the definitive marker.

        Returns
        -------
        list[HCCCatalogEntry]
        """
        return [e for e in self._entries.values() if e.raf_weight > 0.0]

    def all_entries(self) -> list[HCCCatalogEntry]:
        """Return every entry in the catalog."""
        return list(self._entries.values())

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize(hcc: str) -> str:
        """Normalize to uppercase ``HCCnnn``."""
        hcc = hcc.strip().upper()
        if not hcc.startswith("HCC"):
            hcc = f"HCC{hcc}"
        return hcc

    @property
    def size(self) -> int:
        """Number of HCC entries."""
        return len(self._entries)

    def __repr__(self) -> str:
        return f"HCCCatalog(entries={len(self._entries)})"
