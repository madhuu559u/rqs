"""Build the MIMIC-IV dataset for CMS-HCC V28 training.

Joins discharge notes with ICD-10 diagnosis codes, maps ICD-10 codes to HCC
categories, applies CMS V28 hierarchy suppression, and produces a unified
DataFrame ready for patient-level splitting and model training.

Pipeline steps:
    1. Load discharge notes from ``discharge.csv`` (or ``.csv.gz``).
    2. Load diagnoses from ``diagnoses_icd.csv`` (or ``.csv.gz``).
    3. Filter to ICD-10 coded records only (``icd_version == 10``).
    4. Optionally enrich ICD codes with descriptions from ``d_icd_diagnoses.csv``.
    5. Join notes and diagnoses on ``(subject_id, hadm_id)``.
    6. Map ICD-10 codes to HCC categories using the provided ICD-to-HCC map.
    7. Apply CMS V28 hierarchy suppression to the HCC set per admission.

Environment variables (from ``.env``):
    - ``DISCHARGE_CSV`` or ``MIMIC_DATA_PATH`` -- path to ``discharge.csv(.gz)``
    - ``DIAGNOSES_ICD_CSV`` -- path to ``diagnoses_icd.csv(.gz)``
    - ``ICD_DICTIONARY_CSV`` -- path to ``d_icd_diagnoses.csv`` (optional)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


# ── Public API ────────────────────────────────────────────────────────────────


def load_discharge_notes(path: str | Path) -> pd.DataFrame:
    """Load discharge notes from a MIMIC-IV ``discharge.csv`` file.

    Handles both plain ``.csv`` and gzip-compressed ``.csv.gz`` transparently.
    Normalises column names and filters out rows with missing or empty text.

    Parameters
    ----------
    path : str | Path
        Path to ``discharge.csv`` or ``discharge.csv.gz``.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``subject_id`` (int), ``hadm_id`` (int),
        ``text`` (str).  One row per discharge note.

    Raises
    ------
    FileNotFoundError
        If the file does not exist at the given path.
    ValueError
        If required columns are missing from the CSV.
    """
    path = Path(path)
    _assert_file_exists(path, "discharge notes")

    logger.info("Loading discharge notes from %s", path)

    compression = _detect_compression(path)
    df = pd.read_csv(
        path,
        compression=compression,
        dtype={"subject_id": "Int64", "hadm_id": "Int64"},
        low_memory=False,
    )

    # Validate required columns
    _validate_columns(df, required=["subject_id", "hadm_id", "text"], source=str(path))

    # Drop rows with missing identifiers or empty text
    df = df.dropna(subset=["subject_id", "hadm_id", "text"])
    df = df[df["text"].str.strip().str.len() > 0].copy()

    # Deduplicate: keep the longest note per (subject_id, hadm_id)
    df["_note_len"] = df["text"].str.len()
    df = df.sort_values("_note_len", ascending=False)
    df = df.drop_duplicates(subset=["subject_id", "hadm_id"], keep="first")
    df = df.drop(columns=["_note_len"])

    # Keep only the columns we need
    df = df[["subject_id", "hadm_id", "text"]].reset_index(drop=True)

    logger.info(
        "Loaded %d discharge notes (%d unique patients).",
        len(df),
        df["subject_id"].nunique(),
    )
    return df


def load_diagnoses(path: str | Path) -> pd.DataFrame:
    """Load diagnosis records from a MIMIC-IV ``diagnoses_icd.csv`` file.

    Handles both plain ``.csv`` and gzip-compressed ``.csv.gz`` transparently.

    Parameters
    ----------
    path : str | Path
        Path to ``diagnoses_icd.csv`` or ``diagnoses_icd.csv.gz``.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``subject_id`` (int), ``hadm_id`` (int),
        ``icd_code`` (str), ``icd_version`` (int).  Optionally includes
        ``seq_num`` if present in the source file.

    Raises
    ------
    FileNotFoundError
        If the file does not exist at the given path.
    ValueError
        If required columns are missing from the CSV.
    """
    path = Path(path)
    _assert_file_exists(path, "diagnoses ICD")

    logger.info("Loading diagnoses from %s", path)

    compression = _detect_compression(path)
    df = pd.read_csv(
        path,
        compression=compression,
        dtype={
            "subject_id": "Int64",
            "hadm_id": "Int64",
            "icd_code": str,
            "icd_version": "Int64",
        },
        low_memory=False,
    )

    _validate_columns(
        df,
        required=["subject_id", "hadm_id", "icd_code", "icd_version"],
        source=str(path),
    )

    # Drop rows with missing required fields
    df = df.dropna(subset=["subject_id", "hadm_id", "icd_code", "icd_version"])

    # Normalise ICD codes: strip whitespace, uppercase, remove dots
    df["icd_code"] = df["icd_code"].str.strip().str.upper().str.replace(".", "", regex=False)

    # Deduplicate (same admission, same code)
    df = df.drop_duplicates(subset=["subject_id", "hadm_id", "icd_code"])
    df = df.reset_index(drop=True)

    logger.info(
        "Loaded %d diagnosis records (%d unique patients, %d unique ICD codes).",
        len(df),
        df["subject_id"].nunique(),
        df["icd_code"].nunique(),
    )
    return df


def filter_icd10(df: pd.DataFrame) -> pd.DataFrame:
    """Filter a diagnoses DataFrame to ICD-10 records only.

    Parameters
    ----------
    df : pd.DataFrame
        Diagnoses DataFrame with an ``icd_version`` column.

    Returns
    -------
    pd.DataFrame
        Subset where ``icd_version == 10``.  Reset index.
    """
    before = len(df)
    filtered = df[df["icd_version"] == 10].copy().reset_index(drop=True)

    logger.info(
        "ICD-10 filter: %d / %d diagnosis records retained (%.1f%%).",
        len(filtered),
        before,
        len(filtered) / before * 100.0 if before > 0 else 0.0,
    )
    return filtered


def join_notes_diagnoses(notes_df: pd.DataFrame, diag_df: pd.DataFrame) -> pd.DataFrame:
    """Join discharge notes with diagnosis codes on ``(subject_id, hadm_id)``.

    Aggregates ICD-10 codes into a list per admission, then performs an inner
    join so that only admissions with **both** a discharge note and at least one
    ICD-10 code are retained.

    Parameters
    ----------
    notes_df : pd.DataFrame
        Discharge notes with columns ``subject_id``, ``hadm_id``, ``text``.
    diag_df : pd.DataFrame
        ICD-10 diagnoses with columns ``subject_id``, ``hadm_id``,
        ``icd_code``, ``icd_version``.

    Returns
    -------
    pd.DataFrame
        Merged DataFrame with columns: ``subject_id``, ``hadm_id``, ``text``,
        ``icd_codes`` (list of str).
    """
    if notes_df.empty or diag_df.empty:
        logger.warning(
            "Cannot join: notes has %d rows, diagnoses has %d rows.",
            len(notes_df),
            len(diag_df),
        )
        return pd.DataFrame(columns=["subject_id", "hadm_id", "text", "icd_codes"])

    # Aggregate ICD codes into lists per (subject_id, hadm_id)
    code_agg = (
        diag_df.groupby(["subject_id", "hadm_id"], as_index=False)
        .agg(icd_codes=pd.NamedAgg(column="icd_code", aggfunc=list))
    )

    # Inner join on both keys
    merged = notes_df.merge(code_agg, on=["subject_id", "hadm_id"], how="inner")

    # Drop any rows where icd_codes is empty (defensive)
    merged = merged[
        merged["icd_codes"].apply(lambda x: isinstance(x, list) and len(x) > 0)
    ]
    merged = merged.reset_index(drop=True)

    logger.info(
        "Joined %d notes with %d diagnosis groups -> %d matched admissions "
        "(%d unique patients).",
        len(notes_df),
        len(code_agg),
        len(merged),
        merged["subject_id"].nunique() if not merged.empty else 0,
    )
    return merged


def map_to_hcc(df: pd.DataFrame, icd_to_hcc_map: dict[str, str | list[str]]) -> pd.DataFrame:
    """Map ICD-10 codes to HCC categories and add an ``hcc_codes`` column.

    For each row, looks up every ICD-10 code in ``icd_to_hcc_map`` and
    collects the unique HCC codes.  Rows with zero mapped HCC codes are
    retained (they may still be useful as context or negatives).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with an ``icd_codes`` column (list of ICD-10 code strings).
    icd_to_hcc_map : dict[str, str | list[str]]
        Mapping from normalised ICD-10 code (no dots, uppercase) to one or
        more HCC codes.  Values may be a single string (``"HCC19"``) or a
        list (``["HCC19", "HCC85"]``).

    Returns
    -------
    pd.DataFrame
        Input DataFrame with an additional ``hcc_codes`` column (list of str).
    """
    if df.empty:
        df = df.copy()
        df["hcc_codes"] = pd.Series(dtype=object)
        return df

    if not icd_to_hcc_map:
        logger.warning("ICD-to-HCC map is empty; hcc_codes column will be empty lists.")

    def _lookup_hccs(icd_codes: list[str]) -> list[str]:
        hccs: list[str] = []
        seen: set[str] = set()
        for code in icd_codes:
            normalised = code.strip().upper().replace(".", "")
            mapped = icd_to_hcc_map.get(normalised)
            if mapped is None:
                continue
            if isinstance(mapped, str):
                mapped = [mapped]
            for hcc in mapped:
                hcc_norm = hcc.strip().upper()
                if hcc_norm and hcc_norm not in seen:
                    hccs.append(hcc_norm)
                    seen.add(hcc_norm)
        return hccs

    df = df.copy()
    df["hcc_codes"] = df["icd_codes"].apply(_lookup_hccs)

    mapped_count = df["hcc_codes"].apply(len).gt(0).sum()
    total_unique_hccs = set()
    for hcc_list in df["hcc_codes"]:
        total_unique_hccs.update(hcc_list)

    logger.info(
        "HCC mapping: %d / %d admissions have at least one HCC code (%d unique HCCs).",
        mapped_count,
        len(df),
        len(total_unique_hccs),
    )
    return df


def apply_hierarchy(
    df: pd.DataFrame,
    hierarchy_pairs: list[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """Apply CMS V28 hierarchy suppression to HCC codes per admission.

    In the CMS-HCC model, higher-severity HCCs suppress lower-severity HCCs
    within the same disease hierarchy group.  For example, if both HCC17 and
    HCC18 are present and HCC17 suppresses HCC18, then HCC18 is removed.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with an ``hcc_codes`` column (list of HCC code strings).
    hierarchy_pairs : list[tuple[str, str]] | None
        List of ``(higher_hcc, lower_hcc)`` pairs where the higher HCC
        suppresses the lower one.  If ``None`` or empty, no suppression is
        applied.

    Returns
    -------
    pd.DataFrame
        DataFrame with ``hcc_codes`` updated to reflect hierarchy suppression.
        An ``hcc_codes_pre_hierarchy`` column is added to preserve the original
        set for auditing.
    """
    df = df.copy()

    if not hierarchy_pairs:
        logger.info("No hierarchy pairs provided; skipping hierarchy suppression.")
        df["hcc_codes_pre_hierarchy"] = df["hcc_codes"].copy()
        return df

    # Build a lookup: lower_hcc -> set of higher_hccs that suppress it
    suppression_map: dict[str, set[str]] = {}
    for higher, lower in hierarchy_pairs:
        h_norm = higher.strip().upper()
        l_norm = lower.strip().upper()
        if l_norm not in suppression_map:
            suppression_map[l_norm] = set()
        suppression_map[l_norm].add(h_norm)

    def _apply_suppression(hcc_codes: list[str]) -> list[str]:
        hcc_set = set(hcc_codes)
        suppressed: set[str] = set()
        for hcc in hcc_codes:
            higher_set = suppression_map.get(hcc)
            if higher_set and higher_set & hcc_set:
                suppressed.add(hcc)
        return [h for h in hcc_codes if h not in suppressed]

    df["hcc_codes_pre_hierarchy"] = df["hcc_codes"].copy()
    df["hcc_codes"] = df["hcc_codes"].apply(_apply_suppression)

    # Count how many codes were suppressed
    total_before = df["hcc_codes_pre_hierarchy"].apply(len).sum()
    total_after = df["hcc_codes"].apply(len).sum()
    suppressed_count = total_before - total_after

    logger.info(
        "Hierarchy suppression: %d HCC codes suppressed across %d admissions "
        "(%d -> %d total codes).",
        suppressed_count,
        len(df),
        total_before,
        total_after,
    )
    return df


def load_icd_dictionary(path: str | Path) -> dict[str, str]:
    """Load ICD-10 code descriptions from a MIMIC-IV ``d_icd_diagnoses.csv`` file.

    Parameters
    ----------
    path : str | Path
        Path to ``d_icd_diagnoses.csv`` or ``.csv.gz``.

    Returns
    -------
    dict[str, str]
        Mapping from normalised ICD-10 code (no dots, uppercase) to its
        long description string.
    """
    path = Path(path)
    _assert_file_exists(path, "ICD dictionary")

    logger.info("Loading ICD dictionary from %s", path)

    compression = _detect_compression(path)
    df = pd.read_csv(path, compression=compression, dtype=str, low_memory=False)

    # MIMIC-IV d_icd_diagnoses.csv has columns: icd_code, icd_version, long_title
    required = ["icd_code", "long_title"]
    for col in required:
        if col not in df.columns:
            logger.warning(
                "ICD dictionary file missing column '%s'. Available: %s",
                col,
                list(df.columns),
            )
            return {}

    # Filter to ICD-10 if icd_version column exists
    if "icd_version" in df.columns:
        df = df[df["icd_version"].astype(str).str.strip() == "10"]

    df["icd_code"] = df["icd_code"].str.strip().str.upper().str.replace(".", "", regex=False)
    df = df.dropna(subset=["icd_code", "long_title"])

    icd_dict = dict(zip(df["icd_code"], df["long_title"]))

    logger.info("Loaded %d ICD-10 code descriptions.", len(icd_dict))
    return icd_dict


def build_dataset(
    discharge_path: str | Path,
    diagnoses_path: str | Path,
    icd_to_hcc_map: dict[str, str | list[str]],
    icd_dict_path: str | Path | None = None,
    hierarchy_pairs: list[tuple[str, str]] | None = None,
    min_note_length: int = 200,
) -> pd.DataFrame:
    """Build the complete MIMIC-IV dataset for HCC model training.

    Orchestrates the full pipeline: load -> filter -> join -> map -> hierarchy.

    Parameters
    ----------
    discharge_path : str | Path
        Path to ``discharge.csv`` or ``discharge.csv.gz``.
    diagnoses_path : str | Path
        Path to ``diagnoses_icd.csv`` or ``diagnoses_icd.csv.gz``.
    icd_to_hcc_map : dict[str, str | list[str]]
        ICD-10 to HCC mapping dictionary.
    icd_dict_path : str | Path | None
        Optional path to ``d_icd_diagnoses.csv`` for enriching with code
        descriptions.
    hierarchy_pairs : list[tuple[str, str]] | None
        Optional CMS V28 hierarchy pairs for suppression.
    min_note_length : int
        Minimum character length for a discharge note to be included.
        Defaults to 200.

    Returns
    -------
    pd.DataFrame
        Complete dataset with columns: ``subject_id``, ``hadm_id``, ``text``,
        ``icd_codes`` (list), ``hcc_codes`` (list),
        ``hcc_codes_pre_hierarchy`` (list).  Optionally includes
        ``icd_descriptions`` (dict) if ``icd_dict_path`` is provided.

    Raises
    ------
    FileNotFoundError
        If required data files are missing.
    ValueError
        If required columns are missing from CSV files.
    """
    logger.info("=" * 70)
    logger.info("Building MIMIC-IV HCC dataset")
    logger.info("=" * 70)

    # Step 1: Load discharge notes
    logger.info("Step 1/6: Loading discharge notes...")
    notes_df = load_discharge_notes(discharge_path)

    # Apply minimum note length filter
    if min_note_length > 0:
        before = len(notes_df)
        notes_df = notes_df[notes_df["text"].str.len() >= min_note_length].copy()
        notes_df = notes_df.reset_index(drop=True)
        logger.info(
            "Note length filter (>= %d chars): %d / %d notes retained.",
            min_note_length,
            len(notes_df),
            before,
        )

    if notes_df.empty:
        logger.warning("No discharge notes after filtering. Returning empty dataset.")
        return _empty_dataset()

    # Step 2: Load diagnoses
    logger.info("Step 2/6: Loading diagnoses...")
    diag_df = load_diagnoses(diagnoses_path)

    if diag_df.empty:
        logger.warning("No diagnoses loaded. Returning empty dataset.")
        return _empty_dataset()

    # Step 3: Filter to ICD-10
    logger.info("Step 3/6: Filtering to ICD-10 records...")
    diag_icd10 = filter_icd10(diag_df)

    if diag_icd10.empty:
        logger.warning("No ICD-10 diagnoses after filtering. Returning empty dataset.")
        return _empty_dataset()

    # Step 4: Join notes and diagnoses
    logger.info("Step 4/6: Joining notes with diagnoses...")
    merged = join_notes_diagnoses(notes_df, diag_icd10)

    if merged.empty:
        logger.warning("No matched admissions after join. Returning empty dataset.")
        return _empty_dataset()

    # Step 5: Map ICD-10 to HCC
    logger.info("Step 5/6: Mapping ICD-10 codes to HCC categories...")
    merged = map_to_hcc(merged, icd_to_hcc_map)

    # Step 6: Apply hierarchy suppression
    logger.info("Step 6/6: Applying hierarchy suppression...")
    merged = apply_hierarchy(merged, hierarchy_pairs)

    # Optional: Enrich with ICD code descriptions
    if icd_dict_path is not None:
        logger.info("Enriching with ICD-10 code descriptions...")
        icd_dict = load_icd_dictionary(icd_dict_path)
        if icd_dict:
            merged["icd_descriptions"] = merged["icd_codes"].apply(
                lambda codes: {c: icd_dict.get(c, "") for c in codes}
            )
            logger.info("Added ICD descriptions for %d codes.", len(icd_dict))
        else:
            logger.warning("ICD dictionary is empty; skipping description enrichment.")

    # Summary
    logger.info("-" * 70)
    logger.info("Dataset build complete:")
    logger.info("  Total admissions:   %d", len(merged))
    logger.info("  Unique patients:    %d", merged["subject_id"].nunique())
    logger.info("  Unique ICD-10:      %d", _count_unique_codes(merged, "icd_codes"))
    logger.info(
        "  Unique HCC:         %d",
        _count_unique_codes(merged, "hcc_codes"),
    )
    logger.info(
        "  Admissions with HCC: %d",
        merged["hcc_codes"].apply(len).gt(0).sum(),
    )
    logger.info("-" * 70)

    return merged


# ── Private helpers ───────────────────────────────────────────────────────────


def _assert_file_exists(path: Path, label: str) -> None:
    """Raise FileNotFoundError with a clear message if the file is missing.

    Parameters
    ----------
    path : Path
        File path to check.
    label : str
        Human-readable label for the file (used in the error message).
    """
    if not path.exists():
        msg = (
            f"{label} file not found: {path}\n"
            f"Ensure the file exists and the path is correct. "
            f"Check DISCHARGE_CSV / MIMIC_DATA_PATH / DIAGNOSES_ICD_CSV "
            f"environment variables in your .env file."
        )
        logger.error(msg)
        raise FileNotFoundError(msg)


def _detect_compression(path: Path) -> str | None:
    """Detect compression type from file extension.

    Parameters
    ----------
    path : Path
        File path to inspect.

    Returns
    -------
    str | None
        ``"gzip"`` for ``.gz`` files, ``None`` otherwise.
    """
    suffixes = [s.lower() for s in path.suffixes]
    if ".gz" in suffixes:
        return "gzip"
    return None


def _validate_columns(df: pd.DataFrame, required: list[str], source: str) -> None:
    """Validate that a DataFrame contains all required columns.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to validate.
    required : list[str]
        List of required column names.
    source : str
        Source description for error messages.

    Raises
    ------
    ValueError
        If any required columns are missing.
    """
    missing = [col for col in required if col not in df.columns]
    if missing:
        msg = (
            f"Missing required columns in {source}: {missing}. "
            f"Available columns: {list(df.columns)}"
        )
        logger.error(msg)
        raise ValueError(msg)


def _count_unique_codes(df: pd.DataFrame, column: str) -> int:
    """Count unique codes across all list-valued cells in a column.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the column.
    column : str
        Column name containing lists of codes.

    Returns
    -------
    int
        Number of unique codes.
    """
    unique: set[str] = set()
    for code_list in df[column]:
        if isinstance(code_list, list):
            unique.update(code_list)
    return len(unique)


def _empty_dataset() -> pd.DataFrame:
    """Return an empty DataFrame with the full output schema.

    Returns
    -------
    pd.DataFrame
        Empty DataFrame with all expected columns.
    """
    return pd.DataFrame(
        columns=[
            "subject_id",
            "hadm_id",
            "text",
            "icd_codes",
            "hcc_codes",
            "hcc_codes_pre_hierarchy",
        ]
    )
