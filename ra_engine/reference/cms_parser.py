"""Parse CMS V28 reference files into a :class:`CMSReferenceBundle`.

Each ``parse_*`` function is responsible for a single artifact and returns
typed Pydantic models.  The top-level :func:`load_bundle` orchestrates
parsing of every artifact and assembles the complete
:class:`CMSReferenceBundle` including the bidirectional ICD / HCC lookup
dictionaries.
"""

from __future__ import annotations

import csv
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

from ra_engine.reference.schemas import (
    CMSReferenceBundle,
    HCCCoefficient,
    HCCLabel,
    HierarchyGroup,
    HierarchyPair,
    ICDToHCCMapping,
    InteractionTerm,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

_MODULE_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _MODULE_DIR.parent.parent
_DEFAULT_DATA_DIR = _PROJECT_ROOT / "data" / "reference"

# ---------------------------------------------------------------------------
# Individual parsers
# ---------------------------------------------------------------------------


def parse_icd_to_hcc(
    data_dir: Path = _DEFAULT_DATA_DIR,
) -> list[ICDToHCCMapping]:
    """Parse ``v28_icd_to_hcc.csv`` into a list of :class:`ICDToHCCMapping`.

    Expected columns: ``icd10_code, cc_number, hcc_code, cc_label, is_payment_hcc``

    Parameters
    ----------
    data_dir:
        Directory containing the CSV.

    Returns
    -------
    list[ICDToHCCMapping]

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file cannot be parsed.
    """
    data_dir = Path(data_dir)
    filepath = data_dir / "v28_icd_to_hcc.csv"
    if not filepath.exists():
        raise FileNotFoundError(
            f"ICD-to-HCC mapping file not found: {filepath}. "
            "Run cms_downloader.download_all() or place the file manually."
        )

    mappings: list[ICDToHCCMapping] = []
    try:
        with filepath.open("r", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            for row_num, row in enumerate(reader, start=2):  # row 1 = header
                try:
                    icd_code = row["icd10_code"].strip()
                    cc_num = int(row["cc_number"].strip())
                    hcc_code = row["hcc_code"].strip()
                    cc_label = row["cc_label"].strip()
                    is_payment_raw = row["is_payment_hcc"].strip()
                    is_payment = is_payment_raw in ("1", "True", "true", "yes")

                    mappings.append(
                        ICDToHCCMapping(
                            icd10_code=icd_code,
                            cc_number=cc_num,
                            hcc_code=hcc_code,
                            cc_label=cc_label,
                            is_payment_hcc=is_payment,
                        )
                    )
                except (KeyError, ValueError) as exc:
                    logger.warning(
                        "Skipping malformed row %d in %s: %s (row=%s)",
                        row_num,
                        filepath.name,
                        exc,
                        row,
                    )
    except Exception as exc:
        raise ValueError(
            f"Failed to parse ICD-to-HCC file {filepath}: {exc}"
        ) from exc

    logger.info(
        "Parsed %d ICD-to-HCC mappings from %s", len(mappings), filepath.name
    )
    return mappings


def parse_hcc_labels(
    data_dir: Path = _DEFAULT_DATA_DIR,
) -> dict[str, str]:
    """Parse ``v28_hcc_labels.json`` into a dict of ``{hcc_code: description}``.

    Parameters
    ----------
    data_dir:
        Directory containing the JSON file.

    Returns
    -------
    dict[str, str]
        e.g. ``{"HCC1": "HIV/AIDS", ...}``
    """
    data_dir = Path(data_dir)
    filepath = data_dir / "v28_hcc_labels.json"
    if not filepath.exists():
        raise FileNotFoundError(
            f"HCC labels file not found: {filepath}. "
            "Run cms_downloader.download_all() or place the file manually."
        )

    try:
        with filepath.open("r", encoding="utf-8") as fh:
            labels: dict[str, str] = json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(
            f"Failed to parse HCC labels file {filepath}: {exc}"
        ) from exc

    if not isinstance(labels, dict):
        raise ValueError(
            f"Expected a JSON object in {filepath}, got {type(labels).__name__}"
        )

    logger.info("Parsed %d HCC labels from %s", len(labels), filepath.name)
    return labels


def parse_hierarchy(
    data_dir: Path = _DEFAULT_DATA_DIR,
) -> tuple[list[HierarchyGroup], list[HierarchyPair]]:
    """Parse ``v28_hcc_hierarchy.json`` into groups and pairwise relationships.

    The JSON structure has a ``"groups"`` key whose values contain
    ``"ordered_hccs"`` lists.  For each group, every higher-ranked HCC
    suppresses every lower-ranked HCC, yielding the pairwise
    :class:`HierarchyPair` list.

    Parameters
    ----------
    data_dir:
        Directory containing the JSON file.

    Returns
    -------
    tuple[list[HierarchyGroup], list[HierarchyPair]]
        (groups, pairs)
    """
    data_dir = Path(data_dir)
    filepath = data_dir / "v28_hcc_hierarchy.json"
    if not filepath.exists():
        raise FileNotFoundError(
            f"HCC hierarchy file not found: {filepath}. "
            "Run cms_downloader.download_all() or place the file manually."
        )

    try:
        with filepath.open("r", encoding="utf-8") as fh:
            raw: dict[str, Any] = json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(
            f"Failed to parse hierarchy file {filepath}: {exc}"
        ) from exc

    groups_raw = raw.get("groups", {})
    if not isinstance(groups_raw, dict):
        raise ValueError(
            f"Expected 'groups' to be a dict in {filepath}, "
            f"got {type(groups_raw).__name__}"
        )

    groups: list[HierarchyGroup] = []
    pairs: list[HierarchyPair] = []

    for group_name, group_data in groups_raw.items():
        ordered_hccs: list[str] = group_data.get("ordered_hccs", [])
        description: str = group_data.get("description", "Higher suppresses lower")

        groups.append(
            HierarchyGroup(
                group_name=group_name,
                ordered_hccs=ordered_hccs,
                description=description,
            )
        )

        # Generate pairwise relationships: for each pair (i, j) where i < j
        # in the ordered list, the HCC at position i suppresses the HCC at
        # position j.
        for i, higher_hcc in enumerate(ordered_hccs):
            for lower_hcc in ordered_hccs[i + 1 :]:
                pairs.append(
                    HierarchyPair(
                        higher_hcc=higher_hcc,
                        lower_hcc=lower_hcc,
                        group_name=group_name,
                    )
                )

    logger.info(
        "Parsed %d hierarchy groups with %d pairwise relationships from %s",
        len(groups),
        len(pairs),
        filepath.name,
    )
    return groups, pairs


def parse_coefficients(
    data_dir: Path = _DEFAULT_DATA_DIR,
) -> dict[str, HCCCoefficient]:
    """Parse ``v28_coefficients.json`` into a dict of :class:`HCCCoefficient`.

    The JSON is keyed by HCC code (e.g. ``"HCC1"``) with each value containing
    ``"coefficient_community_nondual_aged"`` and ``"description"`` fields.

    Parameters
    ----------
    data_dir:
        Directory containing the JSON file.

    Returns
    -------
    dict[str, HCCCoefficient]
        Keyed by HCC code.
    """
    data_dir = Path(data_dir)
    filepath = data_dir / "v28_coefficients.json"
    if not filepath.exists():
        raise FileNotFoundError(
            f"Coefficients file not found: {filepath}. "
            "Run cms_downloader.download_all() or place the file manually."
        )

    try:
        with filepath.open("r", encoding="utf-8") as fh:
            raw: dict[str, Any] = json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(
            f"Failed to parse coefficients file {filepath}: {exc}"
        ) from exc

    coefficients: dict[str, HCCCoefficient] = {}
    for hcc_code, entry in raw.items():
        try:
            coeff_value = entry.get("coefficient_community_nondual_aged", 0.0)
            description = entry.get("description", "")
            coefficients[hcc_code] = HCCCoefficient(
                hcc_code=hcc_code,
                coefficient=float(coeff_value),
                description=description,
            )
        except (TypeError, ValueError) as exc:
            logger.warning(
                "Skipping malformed coefficient entry for %s: %s", hcc_code, exc
            )

    logger.info(
        "Parsed %d HCC coefficients from %s", len(coefficients), filepath.name
    )
    return coefficients


def parse_interactions(
    data_dir: Path = _DEFAULT_DATA_DIR,
) -> list[InteractionTerm]:
    """Parse ``v28_interactions.csv`` into a list of :class:`InteractionTerm`.

    Expected columns: ``hcc_1, hcc_2, segment, interaction_coefficient``

    If the file is empty (header only) or missing, returns an empty list with
    a warning rather than raising, since interactions are optional for V28.

    Parameters
    ----------
    data_dir:
        Directory containing the CSV.

    Returns
    -------
    list[InteractionTerm]
    """
    data_dir = Path(data_dir)
    filepath = data_dir / "v28_interactions.csv"
    if not filepath.exists():
        logger.warning(
            "Interactions file not found: %s — returning empty list.", filepath
        )
        return []

    interactions: list[InteractionTerm] = []
    try:
        with filepath.open("r", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            for row_num, row in enumerate(reader, start=2):
                try:
                    hcc_a = row["hcc_1"].strip()
                    hcc_b = row["hcc_2"].strip()
                    segment = row.get("segment", "").strip()
                    coeff_raw = row.get("interaction_coefficient", "0").strip()
                    coeff = float(coeff_raw) if coeff_raw else 0.0

                    interaction_id = f"{hcc_a}x{hcc_b}"
                    if segment:
                        interaction_id = f"{interaction_id}_{segment}"

                    interactions.append(
                        InteractionTerm(
                            interaction_id=interaction_id,
                            hcc_a=hcc_a,
                            hcc_b=hcc_b,
                            coefficient=coeff,
                            description=segment,
                        )
                    )
                except (KeyError, ValueError) as exc:
                    logger.warning(
                        "Skipping malformed interaction row %d in %s: %s",
                        row_num,
                        filepath.name,
                        exc,
                    )
    except Exception as exc:
        logger.warning(
            "Failed to parse interactions file %s: %s — returning empty list.",
            filepath,
            exc,
        )
        return []

    logger.info(
        "Parsed %d interaction terms from %s", len(interactions), filepath.name
    )
    return interactions


def parse_icd_descriptions(
    data_dir: Path = _DEFAULT_DATA_DIR,
) -> dict[str, str]:
    """Parse ``icd10_descriptions.csv`` into a dict of ``{icd10_code: description}``.

    Expected columns include ``icd10_code`` and at least one of
    ``long_desc``, ``description``, or ``short_desc``.

    Parameters
    ----------
    data_dir:
        Directory containing the CSV.

    Returns
    -------
    dict[str, str]
        Maps ICD-10 code (with dots, as stored in file) to its description.
    """
    data_dir = Path(data_dir)
    filepath = data_dir / "icd10_descriptions.csv"
    if not filepath.exists():
        logger.warning(
            "ICD-10 descriptions file not found: %s — returning empty dict.",
            filepath,
        )
        return {}

    descriptions: dict[str, str] = {}
    try:
        with filepath.open("r", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(fh)
            for row_num, row in enumerate(reader, start=2):
                try:
                    icd_code = row["icd10_code"].strip()
                    # Prefer long_desc, fall back to description, then short_desc
                    desc = (
                        row.get("long_desc", "").strip()
                        or row.get("description", "").strip()
                        or row.get("short_desc", "").strip()
                    )
                    if icd_code:
                        descriptions[icd_code] = desc
                except KeyError as exc:
                    logger.warning(
                        "Skipping malformed row %d in %s: %s",
                        row_num,
                        filepath.name,
                        exc,
                    )
    except Exception as exc:
        logger.warning(
            "Failed to parse ICD-10 descriptions from %s: %s — returning empty dict.",
            filepath,
            exc,
        )
        return {}

    logger.info(
        "Parsed %d ICD-10 descriptions from %s", len(descriptions), filepath.name
    )
    return descriptions


# ---------------------------------------------------------------------------
# Bundle assembly
# ---------------------------------------------------------------------------


def _build_icd_to_hcc_map(
    mappings: list[ICDToHCCMapping],
) -> dict[str, list[str]]:
    """Build a forward lookup: ICD-10 code (no dots) -> list of HCC codes."""
    icd_map: dict[str, list[str]] = defaultdict(list)
    for m in mappings:
        normalized = m.icd10_code.replace(".", "").upper()
        if m.hcc_code not in icd_map[normalized]:
            icd_map[normalized].append(m.hcc_code)
    return dict(icd_map)


def _build_hcc_to_icd_map(
    mappings: list[ICDToHCCMapping],
) -> dict[str, list[str]]:
    """Build a reverse lookup: HCC code -> list of ICD-10 codes (no dots)."""
    hcc_map: dict[str, list[str]] = defaultdict(list)
    for m in mappings:
        normalized_icd = m.icd10_code.replace(".", "").upper()
        if normalized_icd not in hcc_map[m.hcc_code]:
            hcc_map[m.hcc_code].append(normalized_icd)
    return dict(hcc_map)


def _extract_payable_hccs(
    mappings: list[ICDToHCCMapping],
    labels: dict[str, str],
) -> set[str]:
    """Determine the set of payable (payment) HCC codes.

    Uses ``is_payment_hcc`` from mappings and the full label set as a
    fallback — every HCC in v28_hcc_labels.json is a payment HCC.
    """
    payable: set[str] = set()

    # From the ICD mapping file
    for m in mappings:
        if m.is_payment_hcc:
            payable.add(m.hcc_code)

    # Every HCC in the labels file is a payment HCC
    for hcc_code in labels:
        payable.add(hcc_code)

    return payable


def load_bundle(
    data_dir: Path = _DEFAULT_DATA_DIR,
    *,
    version: str = "V28-PY2026",
) -> CMSReferenceBundle:
    """Load and assemble a complete :class:`CMSReferenceBundle`.

    Parses all available reference files from *data_dir* and constructs
    bidirectional ICD/HCC lookup dictionaries.

    Parameters
    ----------
    data_dir:
        Directory containing reference data files.
    version:
        Version string to embed in the bundle.

    Returns
    -------
    CMSReferenceBundle

    Raises
    ------
    FileNotFoundError
        If critical files (ICD-to-HCC mappings, labels, hierarchy,
        coefficients) are missing.
    ValueError
        If critical files cannot be parsed.
    """
    data_dir = Path(data_dir)
    logger.info("Loading CMS reference bundle from %s", data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(
            f"Reference data directory does not exist: {data_dir}"
        )

    # --- Parse all artifacts ---
    icd_to_hcc = parse_icd_to_hcc(data_dir)
    hcc_labels = parse_hcc_labels(data_dir)
    hierarchy_groups, hierarchy_pairs = parse_hierarchy(data_dir)
    coefficients = parse_coefficients(data_dir)
    interactions = parse_interactions(data_dir)
    # ICD descriptions are informational only; not included in the bundle
    # but parsed here for completeness validation
    _icd_descriptions = parse_icd_descriptions(data_dir)

    # --- Build derived structures ---
    icd_to_hcc_map = _build_icd_to_hcc_map(icd_to_hcc)
    hcc_to_icd_map = _build_hcc_to_icd_map(icd_to_hcc)
    payable_hccs = _extract_payable_hccs(icd_to_hcc, hcc_labels)

    bundle = CMSReferenceBundle(
        version=version,
        icd_to_hcc=icd_to_hcc,
        hcc_labels=hcc_labels,
        hierarchy_groups=hierarchy_groups,
        hierarchy_pairs=hierarchy_pairs,
        coefficients=coefficients,
        interactions=interactions,
        payable_hccs=payable_hccs,
        icd_to_hcc_map=icd_to_hcc_map,
        hcc_to_icd_map=hcc_to_icd_map,
    )

    logger.info(
        "CMS reference bundle loaded: %d ICD mappings, %d HCC labels, "
        "%d hierarchy groups (%d pairs), %d coefficients, %d interactions, "
        "%d payable HCCs",
        len(icd_to_hcc),
        len(hcc_labels),
        len(hierarchy_groups),
        len(hierarchy_pairs),
        len(coefficients),
        len(interactions),
        len(payable_hccs),
    )

    return bundle
