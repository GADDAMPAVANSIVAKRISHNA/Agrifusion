"""Phase 5 Step 5 spatial split, temporal and sequence isolation tests."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

API_ROOT = Path(__file__).resolve().parents[1]
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from app.core.dataset_splits import (
    assign_cv_folds,
    assign_spatial_blocks,
    haversine_km,
    temporal_holdout_cutoff,
    validate_primary_split,
)


class Phase5Step5DatasetSplitTests(unittest.TestCase):
    def test_spatial_blocks_keep_location_and_block_integrity(self) -> None:
        block_counts = {f"b{i}": 10 for i in range(20)}
        block_states = {f"b{i}": {"S1": 10} for i in range(20)}
        assignment = assign_spatial_blocks(block_counts, block_states, seed=42)
        counts = {split: sum(block_counts[b] for b, value in assignment.items() if value == split)
                  for split in ("train", "validation", "test")}
        self.assertGreater(counts["train"], counts["validation"])
        self.assertGreater(counts["validation"], 0)
        self.assertGreater(counts["test"], 0)

        locations = [f"l{i}" for i in range(20)]
        uids = [f"s{i}" for i in range(20)]
        splits = [assignment[f"b{i}"] for i in range(20)]
        self.assertEqual(validate_primary_split(uids, locations, list(block_counts), splits), [])

        bad_splits = list(splits)
        bad_splits[0] = "train"
        bad_splits[1] = "test"
        block_ids = [f"b0"] * 2
        locations = ["shared-location"] * 2
        uids = ["a", "b"]
        violations = validate_primary_split(uids, locations, block_ids, bad_splits[:2])
        self.assertIn("shared_location_group_across_splits", violations)
        self.assertIn("shared_spatial_block_across_splits", violations)

    def test_cv_folds_balance_blocks_and_are_reproducible(self) -> None:
        blocks = [f"b{i}" for i in range(50)]
        counts = {b: i % 7 + 1 for i, b in enumerate(blocks)}
        first = assign_cv_folds(blocks, counts, seed=42, n_folds=5)
        second = assign_cv_folds(blocks, counts, seed=42, n_folds=5)
        self.assertEqual(first, second)
        self.assertEqual(set(first.values()), {0, 1, 2, 3, 4})

    def test_temporal_cutoff_is_exact_day_and_last_fraction(self) -> None:
        dates = [f"2024-01-{day:02d}" for day in range(1, 21)]
        cutoff = temporal_holdout_cutoff(dates, 0.15)
        self.assertEqual(cutoff, "2024-01-18")
        self.assertGreater(haversine_km(28.0, 77.0, 28.1, 77.0), 10.0)

    def test_duplicate_uid_is_detected(self) -> None:
        violations = validate_primary_split(
            ["same", "same"],
            ["loc1", "loc2"],
            ["b1", "b2"],
            ["train", "test"],
        )
        self.assertIn("duplicate_sample_uid", violations)


if __name__ == "__main__":
    unittest.main()
