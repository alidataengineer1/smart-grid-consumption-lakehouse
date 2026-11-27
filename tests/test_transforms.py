"""Tests for the smart-grid lakehouse transforms.

Run with the standard library only (no pytest needed):

    python -m unittest discover -s tests -v

(Also pytest-compatible: ``pytest tests/`` works where pytest is installed.)
"""

import unittest
from datetime import datetime, timedelta
from pathlib import Path
import sys
import tempfile

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generate_data import evolve_meters, generate_meters, generate_readings  # noqa: E402
from src.streaming_sim import micro_batches  # noqa: E402
from src.transforms import (  # noqa: E402
    apply_scd2,
    assert_quality,
    build_ml_features,
    clean_silver,
    gold_daily_by_region,
    gold_hourly_load_curve,
    load_incremental,
    run_quality_checks,
    write_partitioned,
)

START = datetime(2026, 11, 2, 0, 0, 0)


def _small_fixture(days=3, meters=12, seed=42):
    meters_df = generate_meters(n_meters=meters, seed=seed)
    readings = generate_readings(meters_df, START, days, seed=seed)
    return meters_df, readings


class TestGenerator(unittest.TestCase):
    def test_row_count_and_columns(self):
        meters_df, readings = _small_fixture()
        self.assertEqual(len(readings) > 12 * 3 * 48, True)  # readings + dups + late(0)
        self.assertEqual(set(readings.columns),
                         {"reading_id", "meter_id", "reading_timestamp", "kwh",
                          "temperature_c"})

    def test_generator_injects_duplicates_and_dirty_rows(self):
        _, readings = _small_fixture()
        self.assertTrue(readings["reading_id"].duplicated().any(),
                        "expected injected duplicate reading_ids")
        self.assertTrue((readings["kwh"] < 0).any(), "expected injected negatives")


class TestSilverCleaning(unittest.TestCase):
    def test_clean_removes_negatives_spikes_and_bad_rows(self):
        _, readings = _small_fixture()
        silver = clean_silver(readings)
        self.assertTrue((silver["kwh"] >= 0).all())
        self.assertTrue((silver["kwh"] <= 120).all())
        self.assertTrue(silver["reading_timestamp"].notna().all())
        self.assertTrue(silver["meter_id"].str.strip().ne("").all())
        self.assertLess(len(silver), len(readings))

    def test_clean_deduplicates_reading_id(self):
        _, readings = _small_fixture()
        silver = clean_silver(readings)
        self.assertTrue(silver["reading_id"].is_unique)

    def test_enrichment_columns(self):
        _, readings = _small_fixture()
        silver = clean_silver(readings)
        self.assertIn("event_date", silver.columns)
        self.assertIn("is_peak_hour", silver.columns)
        self.assertTrue(set(silver.loc[silver["event_hour"] == 18, "is_peak_hour"]) == {True})


class TestIncrementalLoad(unittest.TestCase):
    def test_only_rows_after_watermark_accepted(self):
        meters_df, readings = _small_fixture(days=2)
        silver = clean_silver(readings)
        watermark = silver["reading_timestamp"].max()
        later = generate_readings(meters_df, START + timedelta(days=2), 1,
                                  seed=99, id_start=100000)
        accepted, quarantined = load_incremental(
            later, watermark, set(silver["reading_id"]))
        self.assertEqual(len(quarantined), 0)
        self.assertGreater(len(accepted), 0)
        # Parseable timestamps must all be after the watermark; rows with
        # unparseable timestamps are accepted here and dropped by Silver
        # cleaning downstream (that is the cleaning layer's job, not the
        # watermark filter's).
        parsed = pd.to_datetime(accepted["reading_timestamp"], errors="coerce")
        self.assertTrue((parsed.dropna() > watermark).all())

    def test_late_rows_older_than_tolerance_quarantined(self):
        meters_df, readings = _small_fixture(days=2)
        silver = clean_silver(readings)
        watermark = silver["reading_timestamp"].max()
        # A row timestamped 2 days before the watermark: far past tolerance.
        stale = pd.DataFrame([{
            "reading_id": "RDG-99999999", "meter_id": "MTR-00001",
            "reading_timestamp": (watermark - timedelta(days=2)).isoformat(),
            "kwh": 1.0, "temperature_c": 5.0}])
        accepted, quarantined = load_incremental(stale, watermark, set())
        self.assertEqual(len(accepted), 0)
        self.assertEqual(len(quarantined), 1)

    def test_no_watermark_accepts_everything(self):
        _, readings = _small_fixture(days=1)
        accepted, quarantined = load_incremental(readings, None)
        self.assertEqual(len(accepted), len(readings))
        self.assertEqual(len(quarantined), 0)


class TestSCD2(unittest.TestCase):
    def test_change_creates_new_version_and_closes_old(self):
        meters_df = generate_meters(n_meters=10, seed=42)
        dim = apply_scd2(pd.DataFrame(), meters_df, "2026-11-02")
        changed = evolve_meters(meters_df, seed=7, change_fraction=0.5)
        dim2 = apply_scd2(dim, changed, "2026-11-16")
        self.assertTrue(dim2[dim2["is_current"]]["meter_id"].is_unique)
        self.assertEqual(len(dim2[dim2["is_current"]]), 10)
        self.assertGreater(len(dim2), 10)  # history rows added
        closed = dim2[~dim2["is_current"]]
        self.assertTrue((closed["valid_to"].notna()).all())

    def test_no_change_is_noop(self):
        meters_df = generate_meters(n_meters=10, seed=42)
        dim = apply_scd2(pd.DataFrame(), meters_df, "2026-11-02")
        dim2 = apply_scd2(dim, meters_df, "2026-11-16")
        self.assertEqual(len(dim2), len(dim))


class TestPartitioningAndGold(unittest.TestCase):
    def test_partitions_sum_to_silver_total(self):
        _, readings = _small_fixture(days=3)
        silver = clean_silver(readings)
        with tempfile.TemporaryDirectory() as tmp:
            manifest = write_partitioned(silver, Path(tmp))
            self.assertEqual(sum(manifest.values()), len(silver))
            self.assertEqual(len(manifest), 3)
            self.assertEqual(len(list(Path(tmp).glob("date=*/part-0000.csv"))), 3)

    def test_partitioned_write_merges_instead_of_overwriting(self):
        """Late rows for an already-loaded date must merge, not wipe the day."""
        _, readings = _small_fixture(days=3)
        silver = clean_silver(readings)
        with tempfile.TemporaryDirectory() as tmp:
            first = write_partitioned(silver, Path(tmp))
            # Second write: a small late batch for the first date only.
            late = silver[silver["event_date"] == silver["event_date"].min()].head(5).copy()
            late["reading_id"] = [f"RDG-LATE-{i}" for i in range(len(late))]
            second = write_partitioned(late, Path(tmp))
            day = str(silver["event_date"].min())
            self.assertEqual(second[day], first[day] + 5)
            total = sum(len(pd.read_csv(f)) for f in Path(tmp).glob("date=*/part-0000.csv"))
            self.assertEqual(total, len(silver) + 5)

    def test_gold_region_totals_match_silver(self):
        meters_df, readings = _small_fixture(days=3)
        silver = clean_silver(readings)
        dim = apply_scd2(pd.DataFrame(), meters_df, "2026-11-02")
        gold = gold_daily_by_region(silver, dim)
        self.assertAlmostEqual(gold["total_kwh"].sum(), silver["kwh"].sum(), places=2)

    def test_load_curve_peaks_in_evening(self):
        _, readings = _small_fixture(days=3)
        silver = clean_silver(readings)
        curve = gold_hourly_load_curve(silver)
        peak_hour = int(curve.loc[curve["mean_kw"].idxmax(), "event_hour"])
        self.assertIn(peak_hour, {17, 18, 19, 20})


class TestMLFeatures(unittest.TestCase):
    def test_lag_matches_previous_day_value(self):
        meters_df, readings = _small_fixture(days=10, meters=6)
        silver = clean_silver(readings)
        feats = build_ml_features(silver)
        self.assertGreater(len(feats), 0)
        # Spot-check a mid-series row: lag must equal the actual value 24h earlier.
        row = feats.iloc[len(feats) // 2]
        meter_rows = feats[feats["meter_id"] == row["meter_id"]]
        earlier = meter_rows[meter_rows["hour_key"] == row["hour_key"] - timedelta(hours=24)]
        if len(earlier):
            self.assertAlmostEqual(row["prev_day_same_hour_kwh"],
                                   earlier.iloc[0]["kwh"], places=3)
        self.assertTrue(feats["rolling_7d_mean_kwh"].notna().all())
        self.assertTrue(feats["next_day_same_hour_kwh"].notna().all())


class TestQualityGates(unittest.TestCase):
    def test_checks_pass_on_clean_silver(self):
        meters_df, readings = _small_fixture(days=2)
        silver = clean_silver(readings)
        dim = apply_scd2(pd.DataFrame(), meters_df, "2026-11-02")
        checks = run_quality_checks(silver, dim)
        self.assertTrue(all(checks.values()), checks)
        assert_quality(silver, dim)  # must not raise

    def test_checks_fail_on_dirty_silver(self):
        _, readings = _small_fixture(days=1)
        silver = clean_silver(readings)
        dirty = silver.copy()
        dirty.loc[dirty.index[0], "kwh"] = 199.0
        checks = run_quality_checks(dirty)
        self.assertFalse(checks["kwh_within_bounds"])
        with self.assertRaises(AssertionError):
            assert_quality(dirty)


class TestStreamingSim(unittest.TestCase):
    def test_micro_batches_cover_all_rows_once(self):
        _, readings = _small_fixture(days=1)
        batches = list(micro_batches(readings, 100))
        total = sum(len(b) for _, b in batches)
        self.assertEqual(total, len(readings))
        seen = pd.concat([b for _, b in batches])
        self.assertEqual(len(seen), len(readings))
        self.assertTrue(seen["reading_timestamp"].is_monotonic_increasing)


if __name__ == "__main__":
    unittest.main()
