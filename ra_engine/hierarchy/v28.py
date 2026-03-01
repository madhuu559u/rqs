"""Deterministic CMS-HCC V28 hierarchy suppression.

Within each hierarchy group the higher-ranked HCC suppresses every
lower-ranked HCC.  For example in the Diabetes group:
    HCC35 > HCC36 > HCC37 > HCC38
If a patient has both HCC37 and HCC38, HCC37 suppresses HCC38.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from ra_engine.reference.schemas import HierarchyGroup
from ra_engine.verifier.schemas import HierarchyExplanation

logger = logging.getLogger(__name__)

# Default path relative to repo root
_DEFAULT_HIERARCHY_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "reference"
    / "v28_hcc_hierarchy.json"
)


class V28HierarchySuppressor:
    """Applies CMS-HCC V28 hierarchy rules.

    Higher-ranked HCCs in the same group suppress (zero-out) lower-ranked
    ones so that only the most severe condition in each group is payable.

    Parameters
    ----------
    hierarchy_path : Path | str | None
        Path to the ``v28_hcc_hierarchy.json`` file.  Mutually exclusive
        with *hierarchy_groups*.
    hierarchy_groups : list[HierarchyGroup] | None
        Pre-parsed hierarchy groups (e.g. from a ``CMSReferenceBundle``).
    """

    def __init__(
        self,
        hierarchy_path: Optional[Path | str] = None,
        hierarchy_groups: Optional[list[HierarchyGroup]] = None,
    ) -> None:
        self._groups: list[HierarchyGroup] = []
        # Map: hcc_code -> group_name
        self._hcc_to_group: dict[str, str] = {}
        # Map: suppressed_hcc -> set of hccs that suppress it
        self._suppression_map: dict[str, set[str]] = {}

        if hierarchy_groups is not None:
            self._groups = list(hierarchy_groups)
            self._build_suppression_map()
        elif hierarchy_path is not None:
            self.load_from_file(Path(hierarchy_path))
        else:
            # Try the default path
            if _DEFAULT_HIERARCHY_PATH.exists():
                self.load_from_file(_DEFAULT_HIERARCHY_PATH)
            else:
                logger.warning(
                    "No hierarchy data supplied and default path %s not found.",
                    _DEFAULT_HIERARCHY_PATH,
                )

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load_from_file(self, path: Path) -> None:
        """Load hierarchy groups from the JSON file on disk.

        Parameters
        ----------
        path : Path
            Absolute or relative path to the ``v28_hcc_hierarchy.json`` file.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Hierarchy file not found: {path}")

        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)

        groups_raw: dict = raw.get("groups", {})
        self._groups = []
        for group_name, group_data in groups_raw.items():
            self._groups.append(
                HierarchyGroup(
                    group_name=group_name,
                    ordered_hccs=group_data["ordered_hccs"],
                    description=group_data.get("description", "Higher suppresses lower"),
                )
            )

        self._build_suppression_map()
        logger.info(
            "Loaded %d hierarchy groups covering %d HCCs.",
            len(self._groups),
            len(self._hcc_to_group),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_suppression_map(self) -> dict[str, set[str]]:
        """Build a mapping of each HCC to the set of HCCs that suppress it.

        Within a group ``[A, B, C, D]``, A suppresses B/C/D, B suppresses
        C/D, etc.  The returned dict maps ``C -> {A, B}`` etc.

        Returns
        -------
        dict[str, set[str]]
            The complete suppression map (also stored on ``self``).
        """
        self._hcc_to_group.clear()
        self._suppression_map.clear()

        for group in self._groups:
            ordered = group.ordered_hccs
            for idx, hcc in enumerate(ordered):
                hcc_norm = self._normalize(hcc)
                self._hcc_to_group[hcc_norm] = group.group_name
                # Every HCC earlier in the list suppresses this one
                suppressors: set[str] = set()
                for higher_idx in range(idx):
                    suppressors.add(self._normalize(ordered[higher_idx]))
                if suppressors:
                    self._suppression_map[hcc_norm] = suppressors

        return self._suppression_map

    @staticmethod
    def _normalize(hcc: str) -> str:
        """Normalize an HCC code to uppercase ``HCCnnn`` form."""
        hcc = hcc.strip().upper()
        if not hcc.startswith("HCC"):
            hcc = f"HCC{hcc}"
        return hcc

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def suppress(
        self, hcc_list: list[str]
    ) -> tuple[list[str], list[HierarchyExplanation]]:
        """Apply hierarchy suppression to a list of HCC codes.

        Parameters
        ----------
        hcc_list : list[str]
            All HCC codes present for the patient (e.g. ``["HCC37", "HCC38", "HCC18"]``).

        Returns
        -------
        tuple[list[str], list[HierarchyExplanation]]
            ``(payable_hccs, explanations)`` where *payable_hccs* is the
            de-duplicated list of HCCs that survive suppression and
            *explanations* records every suppression that occurred.
        """
        normalized = [self._normalize(h) for h in hcc_list]
        present = set(normalized)

        payable: list[str] = []
        explanations: list[HierarchyExplanation] = []

        for hcc in normalized:
            suppressors = self._suppression_map.get(hcc, set())
            # Is any of this HCC's suppressors present?
            active_suppressors = suppressors & present
            if active_suppressors:
                # Pick the highest-ranked suppressor (lowest index in group)
                # for the explanation.  We use the group ordering to find it.
                group_name = self._hcc_to_group[hcc]
                group = self._get_group(group_name)
                if group is not None:
                    ordered_norm = [self._normalize(h) for h in group.ordered_hccs]
                    for h in ordered_norm:
                        if h in active_suppressors:
                            by_hcc = h
                            break
                    else:
                        by_hcc = sorted(active_suppressors)[0]
                else:
                    by_hcc = sorted(active_suppressors)[0]

                explanations.append(
                    HierarchyExplanation(
                        suppressed_hcc=hcc,
                        by_hcc=by_hcc,
                        group=group_name,
                    )
                )
                logger.debug(
                    "Suppressed %s by %s (group: %s)", hcc, by_hcc, group_name
                )
            else:
                if hcc not in payable:
                    payable.append(hcc)

        return payable, explanations

    def is_suppressed(self, hcc: str, by_hcc: str) -> bool:
        """Return True if *by_hcc* suppresses *hcc* under V28 rules.

        Parameters
        ----------
        hcc : str
            The HCC code that might be suppressed (e.g. ``"HCC38"``).
        by_hcc : str
            The potentially higher-ranked HCC (e.g. ``"HCC37"``).

        Returns
        -------
        bool
        """
        hcc_norm = self._normalize(hcc)
        by_norm = self._normalize(by_hcc)
        return by_norm in self._suppression_map.get(hcc_norm, set())

    def get_group_for_hcc(self, hcc: str) -> str | None:
        """Return the hierarchy group name for *hcc*, or ``None``.

        Parameters
        ----------
        hcc : str
            An HCC code such as ``"HCC37"``.

        Returns
        -------
        str | None
        """
        return self._hcc_to_group.get(self._normalize(hcc))

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_group(self, group_name: str) -> HierarchyGroup | None:
        """Find a HierarchyGroup by its group_name."""
        for g in self._groups:
            if g.group_name == group_name:
                return g
        return None

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"V28HierarchySuppressor(groups={len(self._groups)}, "
            f"hccs={len(self._hcc_to_group)})"
        )
