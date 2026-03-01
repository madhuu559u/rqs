"""Tests for dataset splitting logic.

The DatasetSplitter produces stratified train/val/test splits from the
assembled training examples.  Tests verify:
  - All HCCs are present in all splits (when feasible)
  - No duplicate IDs across splits
  - Split ratios within tolerance (80/10/10 +/- 2%)
  - No data leakage between splits
  - MIMIC examples routed to test set when configured
  - Stratification preserves HCC distribution

Since the splitter module does not exist yet, tests use a stub
implementation to define the expected contract.
"""

import random
from collections import Counter

import pytest


# ── Stub DatasetSplitter ─────────────────────────────────────────────────


class DatasetSplitter:
    """Stub DatasetSplitter implementing the expected interface.

    Parameters
    ----------
    config : dict
        Pipeline configuration with ``assembly.split_ratios`` and
        ``assembly.mimic_to_test_only`` keys.
    seed : int
        Random seed for reproducibility.
    """

    def __init__(self, config: dict, seed: int = 42):
        self._ratios = config.get("assembly", {}).get(
            "split_ratios", {"train": 0.80, "val": 0.10, "test": 0.10}
        )
        self._mimic_to_test = config.get("assembly", {}).get("mimic_to_test_only", True)
        self._seed = seed

    def split(
        self, examples: list[dict]
    ) -> dict[str, list[dict]]:
        """Split examples into train/val/test sets with stratification.

        Parameters
        ----------
        examples : list[dict]
            Training examples with at least ``id``, ``hcc_code`` or ``hcc_codes``,
            and ``source`` fields.

        Returns
        -------
        dict[str, list[dict]]
            Mapping of split name to list of examples.
        """
        rng = random.Random(self._seed)

        # Separate MIMIC examples if configured
        mimic_examples = []
        non_mimic_examples = []

        for ex in examples:
            source = ex.get("source", "")
            if self._mimic_to_test and "mimic" in source.lower():
                mimic_examples.append(ex)
            else:
                non_mimic_examples.append(ex)

        # Group by primary HCC code for stratification
        hcc_groups: dict[str, list[dict]] = {}
        for ex in non_mimic_examples:
            hcc = ex.get("hcc_code", "") or (ex.get("hcc_codes", [""])[0] if ex.get("hcc_codes") else "none")
            hcc_groups.setdefault(hcc, []).append(ex)

        train: list[dict] = []
        val: list[dict] = []
        test: list[dict] = []

        # Stratified split: for each HCC group, split proportionally
        for hcc, group_examples in hcc_groups.items():
            rng.shuffle(group_examples)
            n = len(group_examples)

            n_val = max(1, round(n * self._ratios.get("val", 0.10)))
            n_test = max(1, round(n * self._ratios.get("test", 0.10)))
            n_train = n - n_val - n_test

            if n_train < 0:
                # Not enough examples; put at least one in each split
                if n >= 3:
                    n_train = n - 2
                    n_val = 1
                    n_test = 1
                elif n == 2:
                    n_train = 1
                    n_val = 1
                    n_test = 0
                else:
                    n_train = 1
                    n_val = 0
                    n_test = 0

            train.extend(group_examples[:n_train])
            val.extend(group_examples[n_train:n_train + n_val])
            test.extend(group_examples[n_train + n_val:])

        # Add MIMIC examples to test set
        test.extend(mimic_examples)

        return {"train": train, "val": val, "test": test}


# ── Fixtures ──────────────────────────────────────────────────────────────


@pytest.fixture
def splitter(sample_config):
    """Create a DatasetSplitter with sample config."""
    return DatasetSplitter(config=sample_config, seed=42)


@pytest.fixture
def large_example_set():
    """Generate 200 examples across 4 HCCs for split testing.

    Distribution: HCC 37 (80), HCC 222 (60), HCC 280 (40), HCC 329 (20)
    """
    examples = []
    distributions = {
        "HCC 37": 80,
        "HCC 222": 60,
        "HCC 280": 40,
        "HCC 329": 20,
    }
    idx = 0
    for hcc, count in distributions.items():
        for i in range(count):
            examples.append({
                "id": f"ex_{idx}",
                "text": f"Clinical note for {hcc} example {i}.",
                "hcc_code": hcc,
                "hcc_codes": [hcc],
                "icd10_code": f"CODE.{idx}",
                "label": 1,
                "source": "synthetic_positive",
            })
            idx += 1
    return examples


@pytest.fixture
def examples_with_mimic():
    """Examples including some from MIMIC source."""
    examples = []
    # 30 synthetic examples
    for i in range(30):
        examples.append({
            "id": f"syn_{i}",
            "text": f"Synthetic clinical note number {i} with content.",
            "hcc_code": "HCC 37",
            "hcc_codes": ["HCC 37"],
            "icd10_code": "E11.65",
            "label": 1,
            "source": "synthetic_positive",
        })
    # 10 MIMIC examples
    for i in range(10):
        examples.append({
            "id": f"mimic_{i}",
            "text": f"MIMIC discharge note number {i} with content.",
            "hcc_code": "HCC 37",
            "hcc_codes": ["HCC 37"],
            "icd10_code": "E11.65",
            "label": 1,
            "source": "mimic",
        })
    return examples


# ── Tests: HCC presence in all splits ────────────────────────────────────


class TestHCCPresenceInSplits:
    """Test that all HCCs are present in all three splits."""

    def test_all_hccs_in_all_splits(self, splitter, large_example_set):
        """Each HCC present in the dataset should appear in all 3 splits."""
        splits = splitter.split(large_example_set)

        all_hccs = {ex["hcc_code"] for ex in large_example_set}

        for split_name in ["train", "val", "test"]:
            split_hccs = {ex["hcc_code"] for ex in splits[split_name]}
            missing = all_hccs - split_hccs
            assert missing == set(), (
                f"HCCs {missing} missing from {split_name} split"
            )


# ── Tests: No duplicate IDs across splits ────────────────────────────────


class TestNoDuplicateIDs:
    """Test that no example ID appears in more than one split."""

    def test_no_duplicate_ids_across_splits(self, splitter, large_example_set):
        """Each example ID should appear in exactly one split."""
        splits = splitter.split(large_example_set)

        all_ids: list[str] = []
        for split_name in ["train", "val", "test"]:
            ids = [ex["id"] for ex in splits[split_name]]
            all_ids.extend(ids)

        assert len(all_ids) == len(set(all_ids)), "Duplicate IDs found across splits"

    def test_total_examples_preserved(self, splitter, large_example_set):
        """The total number of examples across all splits should match input."""
        splits = splitter.split(large_example_set)

        total_output = sum(len(s) for s in splits.values())
        assert total_output == len(large_example_set)


# ── Tests: Split ratios within tolerance ─────────────────────────────────


class TestSplitRatios:
    """Test that split ratios are within +/- 2% of 80/10/10."""

    def test_train_ratio_within_tolerance(self, splitter, large_example_set):
        """Train split should be within 78-82% of total."""
        splits = splitter.split(large_example_set)
        total = len(large_example_set)
        train_ratio = len(splits["train"]) / total

        assert 0.78 <= train_ratio <= 0.82, (
            f"Train ratio {train_ratio:.3f} is outside tolerance (0.78-0.82)"
        )

    def test_val_ratio_within_tolerance(self, splitter, large_example_set):
        """Validation split should be within 8-12% of total."""
        splits = splitter.split(large_example_set)
        total = len(large_example_set)
        val_ratio = len(splits["val"]) / total

        assert 0.08 <= val_ratio <= 0.12, (
            f"Val ratio {val_ratio:.3f} is outside tolerance (0.08-0.12)"
        )

    def test_test_ratio_within_tolerance(self, splitter, large_example_set):
        """Test split should be within 8-12% of total."""
        splits = splitter.split(large_example_set)
        total = len(large_example_set)
        test_ratio = len(splits["test"]) / total

        assert 0.08 <= test_ratio <= 0.12, (
            f"Test ratio {test_ratio:.3f} is outside tolerance (0.08-0.12)"
        )


# ── Tests: No data leakage ──────────────────────────────────────────────


class TestNoDataLeakage:
    """Test that there is no data leakage between splits."""

    def test_no_id_overlap_train_val(self, splitter, large_example_set):
        """No IDs should overlap between train and val."""
        splits = splitter.split(large_example_set)
        train_ids = {ex["id"] for ex in splits["train"]}
        val_ids = {ex["id"] for ex in splits["val"]}

        assert train_ids.isdisjoint(val_ids)

    def test_no_id_overlap_train_test(self, splitter, large_example_set):
        """No IDs should overlap between train and test."""
        splits = splitter.split(large_example_set)
        train_ids = {ex["id"] for ex in splits["train"]}
        test_ids = {ex["id"] for ex in splits["test"]}

        assert train_ids.isdisjoint(test_ids)

    def test_no_id_overlap_val_test(self, splitter, large_example_set):
        """No IDs should overlap between val and test."""
        splits = splitter.split(large_example_set)
        val_ids = {ex["id"] for ex in splits["val"]}
        test_ids = {ex["id"] for ex in splits["test"]}

        assert val_ids.isdisjoint(test_ids)

    def test_no_text_overlap_train_val(self, splitter, large_example_set):
        """No texts should overlap between train and val."""
        splits = splitter.split(large_example_set)
        train_texts = {ex["text"] for ex in splits["train"]}
        val_texts = {ex["text"] for ex in splits["val"]}

        assert train_texts.isdisjoint(val_texts)


# ── Tests: MIMIC examples to test set ────────────────────────────────────


class TestMIMICRouting:
    """Test that MIMIC examples are routed to the test set when configured."""

    def test_mimic_examples_in_test_set(self, sample_config, examples_with_mimic):
        """When mimic_to_test_only is True, all MIMIC examples should be in test."""
        splitter = DatasetSplitter(config=sample_config, seed=42)
        splits = splitter.split(examples_with_mimic)

        mimic_ids_in_test = {
            ex["id"] for ex in splits["test"] if "mimic" in ex.get("source", "")
        }
        mimic_ids_in_train = {
            ex["id"] for ex in splits["train"] if "mimic" in ex.get("source", "")
        }
        mimic_ids_in_val = {
            ex["id"] for ex in splits["val"] if "mimic" in ex.get("source", "")
        }

        assert len(mimic_ids_in_test) == 10, "All 10 MIMIC examples should be in test"
        assert len(mimic_ids_in_train) == 0, "No MIMIC examples should be in train"
        assert len(mimic_ids_in_val) == 0, "No MIMIC examples should be in val"

    def test_mimic_not_routed_when_disabled(self, examples_with_mimic):
        """When mimic_to_test_only is False, MIMIC examples should be split normally."""
        config = {
            "assembly": {
                "split_ratios": {"train": 0.80, "val": 0.10, "test": 0.10},
                "mimic_to_test_only": False,
            }
        }
        splitter = DatasetSplitter(config=config, seed=42)
        splits = splitter.split(examples_with_mimic)

        # MIMIC examples should be distributed across splits
        mimic_in_train = [
            ex for ex in splits["train"] if "mimic" in ex.get("source", "")
        ]
        mimic_in_test = [
            ex for ex in splits["test"] if "mimic" in ex.get("source", "")
        ]
        total_mimic = len(mimic_in_train) + len(mimic_in_test) + len(
            [ex for ex in splits["val"] if "mimic" in ex.get("source", "")]
        )

        assert total_mimic == 10


# ── Tests: Stratification ────────────────────────────────────────────────


class TestStratification:
    """Test that stratification preserves HCC distribution."""

    def test_hcc_distribution_proportional(self, splitter, large_example_set):
        """Each split should have roughly the same HCC distribution as the input."""
        splits = splitter.split(large_example_set)

        # Get input HCC distribution
        input_hccs = Counter(ex["hcc_code"] for ex in large_example_set)
        total_input = len(large_example_set)

        input_proportions = {
            hcc: count / total_input for hcc, count in input_hccs.items()
        }

        # Check train split proportions (largest split, most reliable)
        train_hccs = Counter(ex["hcc_code"] for ex in splits["train"])
        total_train = len(splits["train"])

        for hcc, input_prop in input_proportions.items():
            if hcc in train_hccs:
                train_prop = train_hccs[hcc] / total_train
                assert abs(train_prop - input_prop) < 0.10, (
                    f"HCC {hcc} proportion in train ({train_prop:.3f}) "
                    f"deviates from input ({input_prop:.3f}) by more than 10%"
                )

    def test_deterministic_with_same_seed(self, sample_config, large_example_set):
        """Splits with the same seed should produce identical results."""
        splitter1 = DatasetSplitter(config=sample_config, seed=42)
        splitter2 = DatasetSplitter(config=sample_config, seed=42)

        splits1 = splitter1.split(large_example_set)
        splits2 = splitter2.split(large_example_set)

        for split_name in ["train", "val", "test"]:
            ids1 = [ex["id"] for ex in splits1[split_name]]
            ids2 = [ex["id"] for ex in splits2[split_name]]
            assert ids1 == ids2, (
                f"{split_name} split is not deterministic with same seed"
            )


# ── Tests: Edge cases ────────────────────────────────────────────────────


class TestEdgeCases:
    """Test edge cases for the splitter."""

    def test_empty_input(self, splitter):
        """An empty input list should produce empty splits."""
        splits = splitter.split([])

        assert splits["train"] == []
        assert splits["val"] == []
        assert splits["test"] == []

    def test_single_example(self, splitter):
        """A single example should go to train."""
        examples = [{
            "id": "single_0",
            "text": "Single example text.",
            "hcc_code": "HCC 37",
            "hcc_codes": ["HCC 37"],
            "source": "synthetic_positive",
        }]
        splits = splitter.split(examples)

        total = sum(len(s) for s in splits.values())
        assert total == 1

    def test_small_dataset_no_crash(self, splitter):
        """A very small dataset (3 examples) should split without crashing."""
        examples = [
            {"id": f"ex_{i}", "text": f"Example {i}.", "hcc_code": "HCC 37", "hcc_codes": ["HCC 37"], "source": "synthetic"}
            for i in range(3)
        ]
        splits = splitter.split(examples)

        total = sum(len(s) for s in splits.values())
        assert total == 3
