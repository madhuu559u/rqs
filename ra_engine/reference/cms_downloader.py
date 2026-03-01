"""Download and cache official CMS V28 reference artifacts.

This module provides functionality to:
- Check for locally cached reference files in data/reference/
- Download official CMS V28 artifacts when local copies are missing
- Compute and verify SHA-256 hashes for file integrity
- Manage a manifest of known file hashes for validation
"""

from __future__ import annotations

import hashlib
import json
import logging
import urllib.request
import urllib.error
from pathlib import Path
from typing import NamedTuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

_MODULE_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _MODULE_DIR.parent.parent          # ra-training-data-factory/
_DEFAULT_DATA_DIR = _PROJECT_ROOT / "data" / "reference"

# ---------------------------------------------------------------------------
# Known reference files that constitute the CMS V28 artifact set
# ---------------------------------------------------------------------------

_CRITICAL_FILES: list[str] = [
    "v28_icd_to_hcc.csv",
    "v28_hcc_labels.json",
    "v28_hcc_hierarchy.json",
    "v28_coefficients.json",
]

_OPTIONAL_FILES: list[str] = [
    "v28_coefficients.csv",
    "v28_hierarchies.csv",
    "v28_interactions.csv",
    "icd10_descriptions.csv",
]

ALL_REFERENCE_FILES: list[str] = _CRITICAL_FILES + _OPTIONAL_FILES

# ---------------------------------------------------------------------------
# CMS download base URL
# ---------------------------------------------------------------------------

_CMS_BASE_URL = (
    "https://www.cms.gov/files/zip/"
    "icd-10-cm-mappings-2024-midyear-final-icd-10-cm-mappings.zip"
)

# ---------------------------------------------------------------------------
# Hash manifest — SHA-256 hashes for integrity verification
# ---------------------------------------------------------------------------

_HASH_MANIFEST_FILENAME = "sha256_manifest.json"


class FileStatus(NamedTuple):
    """Status of a single reference file."""

    filename: str
    exists: bool
    sha256: str | None
    verified: bool | None  # None if no known hash to compare against


class DownloadReport(NamedTuple):
    """Summary of a download / verification run."""

    files_present: list[str]
    files_missing: list[str]
    files_verified: list[str]
    files_failed_verification: list[str]
    errors: list[str]


# ---------------------------------------------------------------------------
# SHA-256 utilities
# ---------------------------------------------------------------------------


def compute_sha256(filepath: Path, *, chunk_size: int = 65_536) -> str:
    """Compute the SHA-256 hex digest for a file.

    Parameters
    ----------
    filepath:
        Absolute or relative path to the file.
    chunk_size:
        Bytes to read per iteration (default 64 KiB).

    Returns
    -------
    str
        Lowercase hex-encoded SHA-256 digest.
    """
    sha = hashlib.sha256()
    with filepath.open("rb") as fh:
        while True:
            data = fh.read(chunk_size)
            if not data:
                break
            sha.update(data)
    return sha.hexdigest()


def _load_hash_manifest(data_dir: Path) -> dict[str, str]:
    """Load the SHA-256 manifest from *data_dir*, returning an empty dict if absent."""
    manifest_path = data_dir / _HASH_MANIFEST_FILENAME
    if not manifest_path.exists():
        return {}
    try:
        with manifest_path.open("r", encoding="utf-8") as fh:
            manifest: dict[str, str] = json.load(fh)
        return manifest
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to load hash manifest at %s: %s", manifest_path, exc)
        return {}


def _save_hash_manifest(data_dir: Path, manifest: dict[str, str]) -> None:
    """Persist the SHA-256 manifest to *data_dir*."""
    manifest_path = data_dir / _HASH_MANIFEST_FILENAME
    try:
        with manifest_path.open("w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, sort_keys=True)
        logger.debug("Saved hash manifest to %s", manifest_path)
    except OSError as exc:
        logger.warning("Failed to save hash manifest at %s: %s", manifest_path, exc)


# ---------------------------------------------------------------------------
# Individual file checks / downloads
# ---------------------------------------------------------------------------


def check_file(
    filename: str,
    data_dir: Path = _DEFAULT_DATA_DIR,
) -> FileStatus:
    """Check whether a reference file exists and verify its hash if possible.

    Parameters
    ----------
    filename:
        Base filename (e.g. ``"v28_icd_to_hcc.csv"``).
    data_dir:
        Directory containing reference data files.

    Returns
    -------
    FileStatus
    """
    filepath = data_dir / filename
    if not filepath.exists():
        return FileStatus(filename=filename, exists=False, sha256=None, verified=None)

    sha = compute_sha256(filepath)
    manifest = _load_hash_manifest(data_dir)
    known_hash = manifest.get(filename)

    if known_hash is None:
        # No known hash — record the current one for future verification
        verified = None
    else:
        verified = sha == known_hash

    return FileStatus(filename=filename, exists=True, sha256=sha, verified=verified)


def _download_single_file(
    filename: str,
    data_dir: Path,
    *,
    timeout: int = 60,
) -> bool:
    """Attempt to download a single reference file from CMS.

    This is a best-effort operation.  CMS does not expose individual CSV files
    at stable URLs — the full rate-setting ZIP must be downloaded and extracted.
    Because the project already ships curated reference CSVs, this function
    primarily logs guidance when a file is missing rather than attempting a
    fragile automated download.

    Returns
    -------
    bool
        True if the file was successfully obtained, False otherwise.
    """
    filepath = data_dir / filename
    if filepath.exists():
        logger.debug("File already present: %s", filepath)
        return True

    logger.warning(
        "Reference file %s is missing from %s. "
        "CMS V28 artifacts are not available as individual downloads. "
        "Please obtain the official CMS-HCC V28 rate announcement ZIP from "
        "https://www.cms.gov/medicare/health-plans/medicareadvtgspecratestats "
        "and extract the required files into %s.",
        filename,
        data_dir,
        data_dir,
    )
    return False


# ---------------------------------------------------------------------------
# Bulk operations
# ---------------------------------------------------------------------------


def verify_all(
    data_dir: Path = _DEFAULT_DATA_DIR,
) -> DownloadReport:
    """Verify that all reference files exist and their hashes match.

    Does **not** attempt to download anything.  Use :func:`download_all` for
    that.

    Parameters
    ----------
    data_dir:
        Directory containing reference data files.

    Returns
    -------
    DownloadReport
    """
    present: list[str] = []
    missing: list[str] = []
    verified: list[str] = []
    failed: list[str] = []
    errors: list[str] = []

    for filename in ALL_REFERENCE_FILES:
        status = check_file(filename, data_dir)
        if status.exists:
            present.append(filename)
            if status.verified is True:
                verified.append(filename)
            elif status.verified is False:
                failed.append(filename)
                errors.append(
                    f"Hash mismatch for {filename}: "
                    f"computed {status.sha256}"
                )
        else:
            missing.append(filename)
            if filename in _CRITICAL_FILES:
                errors.append(f"CRITICAL file missing: {filename}")

    return DownloadReport(
        files_present=present,
        files_missing=missing,
        files_verified=verified,
        files_failed_verification=failed,
        errors=errors,
    )


def download_all(
    data_dir: Path = _DEFAULT_DATA_DIR,
    *,
    force: bool = False,
) -> DownloadReport:
    """Ensure all reference files are present, downloading if necessary.

    Parameters
    ----------
    data_dir:
        Target directory for reference files.  Created if it does not exist.
    force:
        If True, re-download even when files already exist locally.

    Returns
    -------
    DownloadReport
        Summary of files present, missing, verified, and any errors.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest = _load_hash_manifest(data_dir)

    present: list[str] = []
    missing: list[str] = []
    verified: list[str] = []
    failed: list[str] = []
    errors: list[str] = []

    for filename in ALL_REFERENCE_FILES:
        filepath = data_dir / filename
        needs_download = force or not filepath.exists()

        if needs_download:
            success = _download_single_file(filename, data_dir)
            if not success:
                missing.append(filename)
                if filename in _CRITICAL_FILES:
                    errors.append(
                        f"CRITICAL file could not be obtained: {filename}"
                    )
                continue

        # File is present — compute hash
        present.append(filename)
        sha = compute_sha256(filepath)

        known_hash = manifest.get(filename)
        if known_hash is None:
            # First time seeing this file — record its hash
            manifest[filename] = sha
            logger.info(
                "Recorded SHA-256 for %s: %s",
                filename,
                sha,
            )
            verified.append(filename)
        elif sha == known_hash:
            verified.append(filename)
        else:
            failed.append(filename)
            errors.append(
                f"Hash mismatch for {filename}: "
                f"expected {known_hash}, got {sha}"
            )

    _save_hash_manifest(data_dir, manifest)

    report = DownloadReport(
        files_present=present,
        files_missing=missing,
        files_verified=verified,
        files_failed_verification=failed,
        errors=errors,
    )

    # Fail fast on critical files
    critical_missing = [f for f in missing if f in _CRITICAL_FILES]
    if critical_missing:
        msg = (
            f"Cannot proceed: {len(critical_missing)} critical reference "
            f"file(s) missing — {', '.join(critical_missing)}. "
            f"Download them from the CMS website and place in {data_dir}."
        )
        logger.error(msg)
        raise FileNotFoundError(msg)

    return report


def record_current_hashes(
    data_dir: Path = _DEFAULT_DATA_DIR,
) -> dict[str, str]:
    """Compute and persist SHA-256 hashes for all existing reference files.

    Useful for bootstrapping the manifest after a fresh checkout or after
    updating reference files from a new CMS release.

    Parameters
    ----------
    data_dir:
        Directory containing reference data files.

    Returns
    -------
    dict[str, str]
        Mapping of filename to SHA-256 hex digest for every file that exists.
    """
    manifest: dict[str, str] = {}
    for filename in ALL_REFERENCE_FILES:
        filepath = data_dir / filename
        if filepath.exists():
            sha = compute_sha256(filepath)
            manifest[filename] = sha
            logger.info("SHA-256 for %s: %s", filename, sha)
        else:
            logger.debug("Skipping absent file: %s", filename)

    _save_hash_manifest(data_dir, manifest)
    return manifest


def get_data_dir() -> Path:
    """Return the resolved default data directory path."""
    return _DEFAULT_DATA_DIR
