"""MIMIC-IV dataset builder for CMS-HCC V28 training.

Modules:
    build_dataset -- Join, filter, map, and build the MIMIC-IV HCC dataset.
    split         -- Patient-level train / val / test splitting with no leakage.
    stats         -- Dataset statistics and label distribution analysis.
"""

from ra_engine.mimic.build_dataset import (
    build_dataset,
    filter_icd10,
    join_notes_diagnoses,
    load_diagnoses,
    load_discharge_notes,
    load_icd_dictionary,
    map_to_hcc,
    apply_hierarchy,
)
from ra_engine.mimic.split import (
    load_split_manifest,
    load_splits_from_manifest,
    patient_level_split,
    save_split_manifest,
)
from ra_engine.mimic.stats import (
    compute_dataset_stats,
    compute_icd10_distribution,
    compute_label_distribution,
    compute_multi_label_stats,
    print_stats_summary,
    save_stats,
)

__all__ = [
    # build_dataset
    "build_dataset",
    "filter_icd10",
    "join_notes_diagnoses",
    "load_diagnoses",
    "load_discharge_notes",
    "load_icd_dictionary",
    "map_to_hcc",
    "apply_hierarchy",
    # split
    "load_split_manifest",
    "load_splits_from_manifest",
    "patient_level_split",
    "save_split_manifest",
    # stats
    "compute_dataset_stats",
    "compute_icd10_distribution",
    "compute_label_distribution",
    "compute_multi_label_stats",
    "print_stats_summary",
    "save_stats",
]
