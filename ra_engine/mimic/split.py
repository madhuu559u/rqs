"""Patient-level train / validation / test splitting for MIMIC-IV datasets.

Splits by ``subject_id`` to guarantee zero patient leakage between splits.
Unlike example-level splitting, patient-level splitting ensures that all
admissions for a given patient appear in exactly one split -- critical for
clinical ML where the same patient's notes share writing style, condition
history, and vocabulary.

Output format:
    - JSONL files (``train.jsonl``, ``val.jsonl``, ``test.jsonl``) with one
      JSON object per admission.
    - A ``split_manifest.json`` recording which ``subject_id`` values belong
      to each split, for reproducibility and downstream verification.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Public API ────────────────────────────────────────────────────────────────


def patient_level_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """Split a MIMIC dataset by patient (``subject_id``) with no leakage.

    Shuffles the unique ``subject_id`` values deterministically, then assigns
    each patient to exactly one of train / val / test.  All admissions for a
    given patient go into the same split.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with at least a ``subject_id`` column.
    train_ratio : float
        Fraction of patients for the training split.  Default ``0.70``.
    val_ratio : float
        Fraction of patients for the validation split.  Default ``0.15``.
    test_ratio : float
        Fraction of patients for the test split.  Default ``0.15``.
    seed : int
        Random seed for reproducibility.  Default ``42``.

    Returns
    -------
    dict[str, pd.DataFrame]
        ``{"train": DataFrame, "val": DataFrame, "test": DataFrame}``

    Raises
    ------
    ValueError
        If ``subject_id`` column is missing or the DataFrame is empty.
    """
    if df.empty:
        logger.warning("Empty DataFrame passed to patient_level_split.")
        return {"train": df.copy(), "val": df.iloc[0:0].copy(), "test": df.iloc[0:0].copy()}

    if "subject_id" not in df.columns:
        raise ValueError(
            f"DataFrame must contain a 'subject_id' column for patient-level splitting. "
            f"Available columns: {list(df.columns)}"
        )

    # Normalise ratios
    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        logger.warning(
            "Split ratios sum to %.4f (expected 1.0) -- normalising.", ratio_sum
        )
        train_ratio /= ratio_sum
        val_ratio /= ratio_sum
        test_ratio /= ratio_sum

    # Get unique patients and shuffle deterministically
    unique_patients = np.array(sorted(df["subject_id"].unique()))
    rng = np.random.RandomState(seed)
    rng.shuffle(unique_patients)

    n_patients = len(unique_patients)
    n_train = int(round(n_patients * train_ratio))
    n_val = int(round(n_patients * val_ratio))
    # Test gets the remainder to avoid rounding drift
    n_test = n_patients - n_train - n_val

    # Ensure at least 1 patient per split when there are enough patients
    if n_patients >= 3:
        if n_train < 1:
            n_train = 1
        if n_val < 1:
            n_val = 1
        if n_test < 1:
            n_test = 1
        # Re-balance: train absorbs any excess
        excess = (n_train + n_val + n_test) - n_patients
        n_train -= excess

    train_ids = set(unique_patients[:n_train])
    val_ids = set(unique_patients[n_train : n_train + n_val])
    test_ids = set(unique_patients[n_train + n_val :])

    # Partition the DataFrame
    train_df = df[df["subject_id"].isin(train_ids)].copy().reset_index(drop=True)
    val_df = df[df["subject_id"].isin(val_ids)].copy().reset_index(drop=True)
    test_df = df[df["subject_id"].isin(test_ids)].copy().reset_index(drop=True)

    # Verify no patient leakage
    _verify_no_patient_leakage(train_ids, val_ids, test_ids)

    # Verify row counts match
    total_rows = len(train_df) + len(val_df) + len(test_df)
    if total_rows != len(df):
        logger.error(
            "Row count mismatch after split: %d + %d + %d = %d != %d original rows.",
            len(train_df),
            len(val_df),
            len(test_df),
            total_rows,
            len(df),
        )

    splits = {"train": train_df, "val": val_df, "test": test_df}

    logger.info(
        "Patient-level split (seed=%d): "
        "train=%d patients / %d rows, "
        "val=%d patients / %d rows, "
        "test=%d patients / %d rows.",
        seed,
        len(train_ids),
        len(train_df),
        len(val_ids),
        len(val_df),
        len(test_ids),
        len(test_df),
    )

    return splits


def save_split_manifest(
    splits: dict[str, pd.DataFrame],
    output_dir: str | Path,
    seed: int = 42,
) -> Path:
    """Save a JSON manifest recording which patients belong to each split.

    Also saves each split as a JSONL file (``train.jsonl``, ``val.jsonl``,
    ``test.jsonl``) with one JSON object per admission row.

    Parameters
    ----------
    splits : dict[str, pd.DataFrame]
        ``{"train": DataFrame, "val": DataFrame, "test": DataFrame}`` from
        :func:`patient_level_split`.
    output_dir : str | Path
        Directory where output files will be written.  Created if it does
        not exist.
    seed : int
        The random seed used for the split (recorded in the manifest).

    Returns
    -------
    Path
        Absolute path to the saved ``split_manifest.json``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "splits": {},
    }

    for split_name, split_df in splits.items():
        # Save JSONL
        jsonl_path = output_dir / f"{split_name}.jsonl"
        _save_dataframe_as_jsonl(split_df, jsonl_path)

        # Record patient IDs in manifest
        if "subject_id" in split_df.columns:
            patient_ids = sorted(int(pid) for pid in split_df["subject_id"].unique())
        else:
            patient_ids = []

        manifest["splits"][split_name] = {
            "n_patients": len(patient_ids),
            "n_rows": len(split_df),
            "subject_ids": patient_ids,
            "jsonl_file": jsonl_path.name,
        }

        logger.info(
            "Saved %s split: %d patients, %d rows -> %s",
            split_name,
            len(patient_ids),
            len(split_df),
            jsonl_path,
        )

    # Save manifest
    manifest_path = output_dir / "split_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)

    logger.info("Split manifest saved to %s", manifest_path)
    return manifest_path


def load_split_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Load an existing split manifest from JSON.

    Parameters
    ----------
    manifest_path : str | Path
        Path to ``split_manifest.json``.

    Returns
    -------
    dict[str, Any]
        The manifest dictionary with keys ``created_at``, ``seed``, and
        ``splits`` (containing ``subject_ids`` and ``n_rows`` per split).

    Raises
    ------
    FileNotFoundError
        If the manifest file does not exist.
    ValueError
        If the manifest JSON is malformed.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Split manifest not found: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    if not isinstance(manifest, dict) or "splits" not in manifest:
        raise ValueError(
            f"Invalid split manifest format in {manifest_path}. "
            f"Expected a dict with a 'splits' key."
        )

    total_patients = sum(
        s.get("n_patients", 0) for s in manifest["splits"].values()
    )
    total_rows = sum(s.get("n_rows", 0) for s in manifest["splits"].values())

    logger.info(
        "Loaded split manifest from %s: %d splits, %d total patients, %d total rows.",
        manifest_path,
        len(manifest["splits"]),
        total_patients,
        total_rows,
    )
    return manifest


def load_splits_from_manifest(
    manifest_path: str | Path,
) -> dict[str, pd.DataFrame]:
    """Load split DataFrames from JSONL files referenced in a manifest.

    Parameters
    ----------
    manifest_path : str | Path
        Path to ``split_manifest.json``.

    Returns
    -------
    dict[str, pd.DataFrame]
        ``{"train": DataFrame, "val": DataFrame, "test": DataFrame}`` loaded
        from the JSONL files referenced in the manifest.

    Raises
    ------
    FileNotFoundError
        If the manifest or any referenced JSONL file does not exist.
    """
    manifest_path = Path(manifest_path)
    manifest = load_split_manifest(manifest_path)
    manifest_dir = manifest_path.parent

    splits: dict[str, pd.DataFrame] = {}

    for split_name, split_info in manifest["splits"].items():
        jsonl_file = split_info.get("jsonl_file", f"{split_name}.jsonl")
        jsonl_path = manifest_dir / jsonl_file

        if not jsonl_path.exists():
            raise FileNotFoundError(
                f"JSONL file for '{split_name}' split not found: {jsonl_path}"
            )

        records: list[dict] = []
        with open(jsonl_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

        splits[split_name] = pd.DataFrame(records)
        logger.info(
            "Loaded %s split: %d rows from %s",
            split_name,
            len(records),
            jsonl_path,
        )

    return splits


# ── Private helpers ───────────────────────────────────────────────────────────


def _verify_no_patient_leakage(
    train_ids: set, val_ids: set, test_ids: set
) -> None:
    """Verify that no patient appears in more than one split.

    Parameters
    ----------
    train_ids, val_ids, test_ids : set
        Sets of ``subject_id`` values for each split.

    Raises
    ------
    ValueError
        If any patient ID appears in more than one split.
    """
    train_val = train_ids & val_ids
    train_test = train_ids & test_ids
    val_test = val_ids & test_ids

    leaked = train_val | train_test | val_test

    if leaked:
        raise ValueError(
            f"PATIENT LEAKAGE DETECTED: {len(leaked)} patient(s) appear in "
            f"multiple splits. "
            f"train & val overlap: {len(train_val)}, "
            f"train & test overlap: {len(train_test)}, "
            f"val & test overlap: {len(val_test)}. "
            f"First 5 leaked IDs: {sorted(leaked)[:5]}"
        )

    logger.info(
        "Patient leakage check passed: "
        "train=%d, val=%d, test=%d patients (zero overlap).",
        len(train_ids),
        len(val_ids),
        len(test_ids),
    )


def _save_dataframe_as_jsonl(df: pd.DataFrame, path: Path) -> None:
    """Save a DataFrame as a JSONL file (one JSON object per line).

    Handles conversion of list and dict columns, numpy types, and pandas
    nullable integer types to JSON-safe Python types.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to save.
    path : Path
        Output file path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as fh:
        for _, row in df.iterrows():
            record = _row_to_json_safe_dict(row)
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _row_to_json_safe_dict(row: pd.Series) -> dict[str, Any]:
    """Convert a pandas Series (row) to a JSON-serialisable dictionary.

    Converts numpy/pandas types to native Python types to avoid
    ``TypeError`` during ``json.dumps``.

    Parameters
    ----------
    row : pd.Series
        A single row from a DataFrame.

    Returns
    -------
    dict[str, Any]
        JSON-safe dictionary.
    """
    record: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, (list, dict)):
            # Lists and dicts are already JSON-safe (their contents may need
            # conversion but json.dumps handles nested numpy types poorly;
            # in practice MIMIC lists contain plain Python strings/ints).
            record[key] = value
        elif isinstance(value, (np.integer,)):
            record[key] = int(value)
        elif isinstance(value, (np.floating,)):
            record[key] = float(value)
        elif isinstance(value, np.ndarray):
            record[key] = value.tolist()
        elif isinstance(value, (np.bool_,)):
            record[key] = bool(value)
        elif value is None:
            record[key] = None
        elif isinstance(value, float) and np.isnan(value):
            record[key] = None
        else:
            try:
                if pd.isna(value):
                    record[key] = None
                    continue
            except (ValueError, TypeError):
                pass
            record[key] = value
    return record
