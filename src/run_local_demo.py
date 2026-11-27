"""End-to-end local demo using the pandas twin of the Spark pipeline.

Runs the full medallion flow on a laptop with no Spark/JVM, in two loads
to demonstrate incremental processing:

  Load 1 (full)       days 1-14 of synthetic readings -> Bronze/Silver/Gold
  Load 2 (incremental) days 15-16 + late-arriving rows -> watermark filter,
                       late rows inside tolerance accepted, older rows
                       quarantined, SCD Type 2 meter update applied

Writes CSV at each layer (partitioned by event_date for Silver/Gold),
a partition manifest and the watermark state file.

    python -m src.run_local_demo --meters 240 --days 14 --incremental-days 2
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from src.generate_data import evolve_meters, generate_meters, generate_readings
from src.transforms import (
    apply_scd2,
    assert_quality,
    build_ml_features,
    clean_silver,
    gold_daily_by_region,
    gold_daily_by_tariff,
    gold_hourly_load_curve,
    gold_peak_demand_by_feeder,
    load_incremental,
    read_watermark,
    write_partitioned,
    write_watermark,
)


def _write_csv(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def run_load(base: Path, bronze_df: pd.DataFrame, meters_snapshot: pd.DataFrame,
             effective_date: str, state_dir: Path, label: str) -> dict:
    """Run one load (full or incremental) and return a summary dict."""
    state_dir.mkdir(parents=True, exist_ok=True)
    watermark = read_watermark(state_dir)
    existing_ids: set[str] = set()
    silver_existing = base / "silver"
    if silver_existing.exists():
        for f in silver_existing.glob("date=*/part-0000.csv"):
            existing_ids.update(pd.read_csv(f, usecols=["reading_id"])["reading_id"])

    accepted, quarantined = load_incremental(bronze_df, watermark, existing_ids)
    silver_new = clean_silver(accepted)

    # SCD Type 2: merge the new meter snapshot.
    dim_path = base / "dim" / "meters_scd2.csv"
    existing_dim = pd.read_csv(dim_path) if dim_path.exists() else pd.DataFrame()
    dim = apply_scd2(existing_dim, meters_snapshot, effective_date)

    # Quality gate: nothing downstream runs on suspect Silver data.
    assert_quality(silver_new, dim)

    # Partitioned Silver append (one folder per event_date).
    manifest = write_partitioned(silver_new, silver_existing)
    state_manifest = state_dir / "partitions.json"
    merged = json.loads(state_manifest.read_text()) if state_manifest.exists() else {}
    for k, v in manifest.items():
        merged[k] = v  # manifest holds total rows per partition, not deltas
    state_manifest.write_text(json.dumps(merged, indent=2, sort_keys=True))

    if len(quarantined):
        _write_csv(quarantined, base / "quarantine" / f"quarantine_{label}.csv")

    _write_csv(dim, dim_path)
    new_watermark = silver_new["reading_timestamp"].max()
    if pd.notna(new_watermark):
        write_watermark(state_dir, new_watermark.to_pydatetime())

    return {
        "label": label,
        "bronze_rows": len(bronze_df),
        "accepted_rows": len(accepted),
        "quarantined_rows": len(quarantined),
        "silver_new_rows": len(silver_new),
        "silver_partitions": len(manifest),
        "watermark": str(new_watermark),
        "dim_rows": len(dim),
        "dim_current": int(dim["is_current"].sum()),
    }


def build_gold(base: Path) -> dict[str, pd.DataFrame]:
    """Rebuild Gold from the full Silver layer (pure functions of Silver)."""
    silver_parts = [pd.read_csv(f) for f in sorted((base / "silver").glob("date=*/part-0000.csv"))]
    silver = pd.concat(silver_parts, ignore_index=True)
    silver["reading_timestamp"] = pd.to_datetime(silver["reading_timestamp"])
    silver["event_date"] = pd.to_datetime(silver["event_date"]).dt.date
    dim = pd.read_csv(base / "dim" / "meters_scd2.csv")

    gold = {
        "daily_by_region": gold_daily_by_region(silver, dim),
        "daily_by_tariff": gold_daily_by_tariff(silver, dim),
        "hourly_load_curve": gold_hourly_load_curve(silver),
        "peak_demand_by_feeder": gold_peak_demand_by_feeder(silver, dim),
        "ml_features": build_ml_features(silver),
    }
    for name, table in gold.items():
        if name == "daily_by_region":
            write_partitioned(table, base / "gold" / name)
        else:
            _write_csv(table, base / "gold" / f"{name}.csv")
    return gold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meters", type=int, default=240)
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--incremental-days", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start", default="2026-11-02")
    parser.add_argument("--base-path", default="data/lakehouse")
    args = parser.parse_args()

    base = Path(args.base_path)
    state_dir = base / "_state"
    start = datetime.fromisoformat(args.start)

    # ---- Load 1: full -------------------------------------------------
    meters_v1 = generate_meters(n_meters=args.meters, seed=args.seed)
    bronze_v1 = generate_readings(meters_v1, start, args.days, seed=args.seed)
    _write_csv(bronze_v1, base / "bronze" / "readings_full.csv")
    summary1 = run_load(base, bronze_v1, meters_v1, start.date().isoformat(),
                        state_dir, "full")
    print(f"[full] Bronze {summary1['bronze_rows']:,} -> accepted "
          f"{summary1['accepted_rows']:,} -> Silver +{summary1['silver_new_rows']:,} "
          f"({summary1['silver_partitions']} partitions), "
          f"quarantined {summary1['quarantined_rows']}")

    # ---- Load 2: incremental + SCD2 + late rows -----------------------
    meters_v2 = evolve_meters(meters_v1, seed=7, change_fraction=0.08)
    start2 = start + timedelta(days=args.days)
    bronze_v2 = generate_readings(meters_v2, start2, args.incremental_days,
                                  seed=args.seed + 1, late_rows=200,
                                  id_start=len(bronze_v1))
    _write_csv(bronze_v2, base / "bronze" / "readings_incremental.csv")
    summary2 = run_load(base, bronze_v2, meters_v2, start2.date().isoformat(),
                        state_dir, "incremental")
    print(f"[incremental] Bronze {summary2['bronze_rows']:,} -> accepted "
          f"{summary2['accepted_rows']:,} -> Silver +{summary2['silver_new_rows']:,} "
          f"({summary2['silver_partitions']} partitions), "
          f"quarantined {summary2['quarantined_rows']}")
    print(f"SCD2 dim: {summary2['dim_rows']} rows, "
          f"{summary2['dim_current']} current meters "
          f"(+{summary2['dim_rows'] - summary2['dim_current']} history rows)")

    # ---- Gold (rebuilt from full Silver) ------------------------------
    gold = build_gold(base)
    total_kwh = float(gold["daily_by_region"]["total_kwh"].sum())
    print(f"Gold: {len(gold['daily_by_region'])} region-days, "
          f"{len(gold['ml_features']):,} ML feature rows, "
          f"total {total_kwh:,.1f} kWh across "
          f"{gold['daily_by_region']['event_date'].nunique()} days")
    print("\nTop regions by total consumption (MWh):")
    top = (gold["daily_by_region"].groupby("region")["total_kwh"].sum()
           .sort_values(ascending=False) / 1000)
    print(top.round(2).to_string())
    print("\nPeak demand hours (mean kW per meter):")
    print(gold["hourly_load_curve"].nlargest(3, "mean_kw")
          [["event_hour", "mean_kw", "total_kwh"]].to_string(index=False))


if __name__ == "__main__":
    main()
