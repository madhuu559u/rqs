"""Compute Risk Adjustment Factor (RAF) scores using CMS V28 coefficients.

The RAF score is the sum of HCC coefficients for a patient's documented
conditions.  This module handles three stages:

    1. **Raw RAF** -- sum of coefficients for all *supported* HCCs
       (before hierarchy suppression).
    2. **Final RAF** -- sum of coefficients for *payable* HCCs
       (after hierarchy suppression removes lower-ranked duplicates).
    3. **Interaction RAF** -- adds CMS-defined interaction terms
       when specific HCC combinations co-occur.

Usage::

    from ra_engine.scoring.raf import RAFCalculator

    calc = RAFCalculator("data/reference/v28_coefficients.json")
    raw  = calc.compute_raw(["HCC37", "HCC38", "HCC226"])
    final = calc.compute_final(["HCC37", "HCC226"])  # HCC38 suppressed
    layer = calc.get_raf_layer(
        supported_hccs_raw=["HCC37", "HCC38", "HCC226"],
        payable_hccs_final=["HCC37", "HCC226"],
    )
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional, Union

from ra_engine.verifier.schemas import RAFLayer

logger = logging.getLogger(__name__)

# Default coefficient key used from the JSON structure.
# CMS publishes several model segments; community non-dual aged is the
# most commonly used baseline for MA risk adjustment.
_DEFAULT_COEFF_KEY = "coefficient_community_nondual_aged"


class RAFCalculator:
    """Compute RAF scores from CMS-HCC V28 coefficients.

    Parameters
    ----------
    coefficients_path_or_dict : Path | str | dict
        Either a filesystem path to ``v28_coefficients.json`` *or* a
        pre-loaded ``dict`` mapping HCC codes to coefficient records.
    coefficient_key : str
        Which coefficient column to use from each HCC record.
        Defaults to ``"coefficient_community_nondual_aged"``.
    """

    def __init__(
        self,
        coefficients_path_or_dict: Union[Path, str, dict],
        coefficient_key: str = _DEFAULT_COEFF_KEY,
    ) -> None:
        self._coefficient_key = coefficient_key

        if isinstance(coefficients_path_or_dict, dict):
            self._raw_coefficients: dict = coefficients_path_or_dict
        else:
            path = Path(coefficients_path_or_dict)
            if not path.exists():
                raise FileNotFoundError(
                    f"Coefficients file not found: {path}"
                )
            with open(path, encoding="utf-8") as fh:
                self._raw_coefficients = json.load(fh)

        # Build a normalized lookup: "HCC37" -> 0.166
        self._coefficients: dict[str, float] = {}
        self._descriptions: dict[str, str] = {}
        for hcc_code, record in self._raw_coefficients.items():
            norm = self._normalize(hcc_code)
            if isinstance(record, dict):
                coeff = record.get(self._coefficient_key, 0.0)
                desc = record.get("description", "")
            else:
                # If the value is a plain float (alternative format)
                coeff = float(record)
                desc = ""
            self._coefficients[norm] = float(coeff)
            self._descriptions[norm] = desc

        logger.info(
            "RAFCalculator loaded %d HCC coefficients (key=%s).",
            len(self._coefficients),
            self._coefficient_key,
        )

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize(hcc: str) -> str:
        """Normalize an HCC code to uppercase ``HCCnnn`` form."""
        hcc = hcc.strip().upper()
        if not hcc.startswith("HCC"):
            hcc = f"HCC{hcc}"
        return hcc

    # ------------------------------------------------------------------
    # Core computation
    # ------------------------------------------------------------------

    def get_coefficient(self, hcc_code: str) -> float:
        """Return the coefficient for a single HCC code.

        Parameters
        ----------
        hcc_code : str
            An HCC code such as ``"HCC37"`` or ``"37"``.

        Returns
        -------
        float
            The coefficient value, or ``0.0`` if the code is not found.
        """
        norm = self._normalize(hcc_code)
        coeff = self._coefficients.get(norm)
        if coeff is None:
            logger.warning(
                "No coefficient found for %s; using 0.0.", norm
            )
            return 0.0
        return coeff

    def compute_raw(self, supported_hccs: list[str]) -> float:
        """Sum coefficients for all supported HCCs (pre-hierarchy).

        Parameters
        ----------
        supported_hccs : list[str]
            HCC codes that have clinical evidence support, before
            hierarchy suppression has been applied.

        Returns
        -------
        float
            The raw RAF score (sum of coefficients).
        """
        total = 0.0
        for hcc in supported_hccs:
            total += self.get_coefficient(hcc)
        return round(total, 4)

    def compute_final(self, payable_hccs: list[str]) -> float:
        """Sum coefficients for payable HCCs (post-hierarchy).

        Parameters
        ----------
        payable_hccs : list[str]
            HCC codes that survive hierarchy suppression and are
            payable under the CMS-HCC model.

        Returns
        -------
        float
            The final RAF score (sum of payable coefficients).
        """
        total = 0.0
        for hcc in payable_hccs:
            total += self.get_coefficient(hcc)
        return round(total, 4)

    def compute_with_interactions(
        self,
        payable_hccs: list[str],
        interactions: Optional[list[dict]] = None,
    ) -> float:
        """Compute RAF including interaction terms.

        CMS defines interaction terms that add incremental value when
        certain HCC combinations co-occur (e.g., diabetes + CHF).
        This method computes the base payable RAF and then adds any
        applicable interaction bonuses.

        Parameters
        ----------
        payable_hccs : list[str]
            HCC codes after hierarchy suppression.
        interactions : list[dict] | None
            Optional list of interaction term definitions, each with
            keys ``"hcc_a"``, ``"hcc_b"``, and ``"coefficient"``.
            If ``None``, only the base RAF is returned.

        Returns
        -------
        float
            The RAF score including any applicable interaction terms.
        """
        base_raf = self.compute_final(payable_hccs)

        if not interactions:
            return base_raf

        normalized_set = {self._normalize(h) for h in payable_hccs}
        interaction_bonus = 0.0

        for term in interactions:
            hcc_a = self._normalize(term.get("hcc_a", ""))
            hcc_b = self._normalize(term.get("hcc_b", ""))
            coeff = float(term.get("coefficient", 0.0))

            if hcc_a in normalized_set and hcc_b in normalized_set:
                interaction_id = term.get(
                    "interaction_id", f"{hcc_a}_x_{hcc_b}"
                )
                logger.debug(
                    "Interaction %s applies: %s + %s -> +%.4f",
                    interaction_id,
                    hcc_a,
                    hcc_b,
                    coeff,
                )
                interaction_bonus += coeff

        total = base_raf + interaction_bonus
        return round(total, 4)

    # ------------------------------------------------------------------
    # Schema output
    # ------------------------------------------------------------------

    def get_raf_layer(
        self,
        supported_hccs_raw: list[str],
        payable_hccs_final: list[str],
    ) -> RAFLayer:
        """Build the ``RAFLayer`` schema object for the output contract.

        Parameters
        ----------
        supported_hccs_raw : list[str]
            All supported HCC codes before hierarchy suppression.
        payable_hccs_final : list[str]
            Payable HCC codes after hierarchy suppression.

        Returns
        -------
        RAFLayer
            The RAF layer with raw and final scores, ready for
            inclusion in the ``RAEngineOutput``.
        """
        raw_raf = self.compute_raw(supported_hccs_raw)
        final_raf = self.compute_final(payable_hccs_final)

        # Determine coefficient source: if any HCC had a missing
        # coefficient, flag it.
        all_hccs = set(supported_hccs_raw) | set(payable_hccs_final)
        has_missing = any(
            self._normalize(h) not in self._coefficients for h in all_hccs
        )
        coeff_source = "cms" if not has_missing else "cms_partial"

        return RAFLayer(
            coeff_source=coeff_source,
            raf_supported_raw=raw_raf,
            raf_payable_final=final_raf,
        )

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def get_description(self, hcc_code: str) -> str:
        """Return the CMS description for an HCC code.

        Parameters
        ----------
        hcc_code : str
            An HCC code such as ``"HCC37"``.

        Returns
        -------
        str
            The description string, or empty string if not found.
        """
        return self._descriptions.get(self._normalize(hcc_code), "")

    @property
    def available_hccs(self) -> list[str]:
        """Return sorted list of all HCC codes with known coefficients."""
        return sorted(self._coefficients.keys())

    def __repr__(self) -> str:
        return (
            f"RAFCalculator(hccs={len(self._coefficients)}, "
            f"key={self._coefficient_key!r})"
        )
