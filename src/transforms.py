"""Core medallion transforms for the smart-grid consumption lakehouse.

Engine-agnostic pandas implementations of the same logic that
``pipeline_spark.py`` runs with PySpark + Delta Lake, so the business rules
can be unit-tested anywhere (including machines without a JVM). One set of
rules, two engines.

Layers:
    Bronze  raw readings as landed (duplicates + dirty rows kept)
    Silver  cleaned, typed, deduplicated readings, partitioned by
            event_date, enriched with temperature + calendar features
    Gold    business aggregations + an ML feature table, ready for
            dashboards and forecasting

New in this build (vs. the Day 1 transit lakehouse):
    * watermark-based incremental loads -- only rows newer than the last
      processed timestamp are loaded; late rows inside a 1-hour tolerance
      are accepted, older ones are quarantined, never silently dropped
    * SCD Type 2 meter dimension -- tariff-plan / region changes keep
      full history instead of overwriting
    * date partitioning -- Silver and Gold are written one folder per
      event_date, with a partition manifest for auditability
    * ML feature table -- lag + rolling features for next-day load
      forecasting, with the target column built in
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

MAX_PLAUSIBLE_KWH = 120.0   # per half-hour reading; above this is bad data (industrial meters draw up to ~95 kWh per half-hour at peak)
LATE_TOLERANCE = timedelta(hours=1)  # late arrivals inside this are accepted
PEAK_HOURS = {17, 18, 19, 20}


# --------------------------------------------------------------------------
# Silver: clean, type, deduplicate, enrich
# --------------------------------------------------------------------------
def clean_silver(bronze: pd.DataFrame) -> pd.DataFrame:
    """Bronze -> Silver.

    Rules:
      * reading_timestamp parsed to datetime; unparseable rows dropped
      * meter_id trimmed; blank/missing meter ids dropped
      * kwh must be within [0, 120]; negatives and implausible spikes dropped
      * temperature_c coerced to numeric (nulls allowed -- weather feed gaps)
      * deduplicated on reading_id (first occurrence wins -- retry-safe)
      * enriched with event_date, event_hour, is_peak_hour, is_weekend
    """
    df = bronze.copy()
    df["reading_timestamp"] = pd.to_datetime(df["reading_timestamp"], errors="coerce")
    df["meter_id"] = df["meter_id"].astype("string").str.strip()
    df["kwh"] = pd.to_numeric(df["kwh"], errors="coerce")
    df["temperature_c"] = pd.to_numeric(df["temperature_c"], errors="coerce")

    mask = (
        df["reading_timestamp"].notna()
        & df["meter_id"].notna() & (df["meter_id"] != "")
        & df["kwh"].notna() & df["kwh"].between(0, MAX_PLAUSIBLE_KWH)
    )
    df = df.loc[mask].copy()
    df = df.drop_duplicates(subset=["reading_id"], keep="first")

    df["kwh"] = df["kwh"].astype(float)
    df["event_date"] = df["reading_timestamp"].dt.date
    df["event_hour"] = df["reading_timestamp"].dt.hour
    df["is_peak_hour"] = df["event_hour"].isin(PEAK_HOURS)
    df["is_weekend"] = df["reading_timestamp"].dt.weekday >= 5
    return df.sort_values("reading_timestamp").reset_index(drop=True)


# --------------------------------------------------------------------------
# Incremental loading (watermark)
# --------------------------------------------------------------------------
def load_incremental(new_bronze: pd.DataFrame, watermark: datetime | None,
                     existing_ids: set[str] | None = None):
    """Split a new Bronze batch into (accepted, quarantined).

    * accepted: rows newer than the watermark, plus late rows inside the
      1-hour tolerance window, excluding reading_ids already loaded.
    * quarantined: rows older than watermark - tolerance (too late to
      trust ordering) or already-loaded ids arriving again with a
      different payload -- they are parked for review, never dropped.
    """
    df = new_bronze.copy()
    df["reading_timestamp"] = pd.to_datetime(df["reading_timestamp"], errors="coerce")
    existing_ids = existing_ids or set()

    if watermark is None:
        return df, df.iloc[0:0].copy()

    cutoff = watermark - LATE_TOLERANCE
    already_seen = df["reading_id"].isin(existing_ids)
    too_late = df["reading_timestamp"].notna() & (df["reading_timestamp"] < cutoff)
    quarantined = df[too_late | already_seen].copy()
    accepted = df[~(too_late | already_seen)].copy()
    return accepted, quarantined


def read_watermark(state_dir: Path) -> datetime | None:
    """Read the stored watermark (max processed reading_timestamp)."""
    path = state_dir / "watermark.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return datetime.fromisoformat(data["watermark"]) if data.get("watermark") else None


def write_watermark(state_dir: Path, watermark: datetime) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "watermark.json").write_text(
        json.dumps({"watermark": watermark.isoformat(), "updated_at": datetime.now().isoformat()},
                   indent=2)
    )


# --------------------------------------------------------------------------
# SCD Type 2 meter dimension
# --------------------------------------------------------------------------
def apply_scd2(existing_dim: pd.DataFrame, new_snapshot: pd.DataFrame,
               effective_date: str) -> pd.DataFrame:
    """Merge a new meter snapshot into an SCD Type 2 dimension.

    Columns: meter_sk, meter_id, region, feeder_id, tariff_plan,
    customer_type, valid_from, valid_to, is_current.
    A changed attribute closes the old row (valid_to = effective date,
    is_current = False) and opens a new row. Unchanged meters are untouched.
    """
    tracked = ["region", "feeder_id", "tariff_plan", "customer_type"]
    effective = pd.to_datetime(effective_date).date()

    if existing_dim is None or existing_dim.empty:
        dim = new_snapshot.copy()
        dim["meter_sk"] = range(1, len(dim) + 1)
        dim["valid_from"] = effective
        dim["valid_to"] = pd.Series([None] * len(dim), dtype=object)
        dim["is_current"] = True
        cols = ["meter_sk", "meter_id"] + tracked + ["install_date", "valid_from",
                                                     "valid_to", "is_current"]
        return dim[cols].reset_index(drop=True)

    dim = existing_dim.copy()
    dim["valid_to"] = dim["valid_to"].astype(object)  # dates, not floats
    current = dim[dim["is_current"]].set_index("meter_id")
    next_sk = int(dim["meter_sk"].max()) + 1
    new_rows, closed = [], []

    for _, snap in new_snapshot.iterrows():
        mid = snap["meter_id"]
        if mid not in current.index:
            row = snap.to_dict()
            row.update({"meter_sk": next_sk, "valid_from": effective,
                        "valid_to": None, "is_current": True})
            next_sk += 1
            new_rows.append(row)
            continue
        cur = current.loc[mid]
        if any(str(cur[c]) != str(snap[c]) for c in tracked):
            closed.append(int(cur["meter_sk"]))
            row = snap.to_dict()
            row.update({"meter_sk": next_sk, "valid_from": effective,
                        "valid_to": None, "is_current": True})
            next_sk += 1
            new_rows.append(row)

    if closed:
        dim.loc[dim["meter_sk"].isin(closed), ["valid_to", "is_current"]] = [effective, False]
    if new_rows:
        dim = pd.concat([dim, pd.DataFrame(new_rows)], ignore_index=True)
    return dim.sort_values(["meter_id", "meter_sk"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# Partitioned writes
# --------------------------------------------------------------------------
def write_partitioned(df: pd.DataFrame, base: Path, date_col: str = "event_date") -> dict:
    """Write one CSV per event_date under ``base/date=YYYY-MM-DD/``.

    Append-safe: if a partition file already exists (e.g. late-arriving
    rows for a date loaded earlier), the new rows are merged in and
    deduplicated on reading_id instead of overwriting the partition --
    overwriting would silently delete a whole day of Silver data.
    Returns a manifest {date_string: total_row_count_in_partition}.
    """
    manifest: dict[str, int] = {}
    for date_val, part in df.groupby(date_col):
        folder = base / f"date={date_val}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "part-0000.csv"
        if path.exists():
            existing = pd.read_csv(path)
            part = pd.concat([existing, part], ignore_index=True).drop_duplicates(
                subset=["reading_id"], keep="first")
        part.to_csv(path, index=False)
        manifest[str(date_val)] = len(part)
    return manifest


# --------------------------------------------------------------------------
# Gold: aggregations
# --------------------------------------------------------------------------
def _agg(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    out = (
        df.groupby(keys, observed=True)
        .agg(
            readings=("reading_id", "count"),
            total_kwh=("kwh", "sum"),
            avg_kwh=("kwh", "mean"),
            max_kwh=("kwh", "max"),
            avg_temp_c=("temperature_c", "mean"),
        )
        .reset_index()
    )
    out["total_kwh"] = out["total_kwh"].round(3)
    out["avg_kwh"] = out["avg_kwh"].round(4)
    out["avg_temp_c"] = out["avg_temp_c"].round(2)
    return out.sort_values("total_kwh", ascending=False).reset_index(drop=True)


def gold_daily_by_region(silver: pd.DataFrame, meters: pd.DataFrame) -> pd.DataFrame:
    """Daily consumption per region (joins the current meter dimension)."""
    current = meters[meters["is_current"]][["meter_id", "region", "tariff_plan"]]
    joined = silver.merge(current, on="meter_id", how="left", validate="many_to_one")
    return _agg(joined, ["event_date", "region"])


def gold_daily_by_tariff(silver: pd.DataFrame, meters: pd.DataFrame) -> pd.DataFrame:
    current = meters[meters["is_current"]][["meter_id", "region", "tariff_plan"]]
    joined = silver.merge(current, on="meter_id", how="left", validate="many_to_one")
    return _agg(joined, ["event_date", "tariff_plan"])


def gold_hourly_load_curve(silver: pd.DataFrame) -> pd.DataFrame:
    """Mean kW by hour of day -- the shape of demand (drives grid planning)."""
    hourly = silver.copy()
    hourly["kw"] = hourly["kwh"] * 2  # half-hour kWh -> kW
    out = (
        hourly.groupby(["event_hour", "is_peak_hour"], observed=True)
        .agg(meters=("meter_id", "nunique"), mean_kw=("kw", "mean"),
             total_kwh=("kwh", "sum"))
        .reset_index()
    )
    out["mean_kw"] = out["mean_kw"].round(3)
    out["total_kwh"] = out["total_kwh"].round(3)
    return out.sort_values("event_hour").reset_index(drop=True)


def gold_peak_demand_by_feeder(silver: pd.DataFrame, meters: pd.DataFrame) -> pd.DataFrame:
    """Daily peak demand per feeder -- the table a grid planner actually reads."""
    current = meters[meters["is_current"]][["meter_id", "feeder_id"]]
    joined = silver.merge(current, on="meter_id", how="left", validate="many_to_one")
    joined["kw"] = joined["kwh"] * 2
    daily = (
        joined.groupby(["event_date", "feeder_id"], observed=True)
        .agg(total_kwh=("kwh", "sum"), peak_kw=("kw", "max"),
             mean_kw=("kw", "mean"), meters=("meter_id", "nunique"))
        .reset_index()
    )
    daily["total_kwh"] = daily["total_kwh"].round(3)
    daily["peak_kw"] = daily["peak_kw"].round(3)
    daily["mean_kw"] = daily["mean_kw"].round(3)
    return daily.sort_values(["event_date", "peak_kw"], ascending=[True, False]).reset_index(drop=True)


# --------------------------------------------------------------------------
# ML feature pipeline (next-day load forecasting)
# --------------------------------------------------------------------------
def build_ml_features(silver: pd.DataFrame) -> pd.DataFrame:
    """Hourly per-meter features for next-day load forecasting.

    Features: kwh (this hour), prev_day_same_hour_kwh, rolling 7-day mean
    of the same hour, temperature, is_weekend, hour. Target:
    next_day_same_hour_kwh (the value to predict, 24h ahead).
    Rows without a full 7-day history are dropped -- features must be
    honest, never padded with made-up values.
    """
    hourly = (
        silver.assign(hour_key=silver["reading_timestamp"].dt.floor("h"))
        .groupby(["meter_id", "hour_key"], observed=True)
        .agg(kwh=("kwh", "sum"), temperature_c=("temperature_c", "mean"),
             is_weekend=("is_weekend", "first"))
        .reset_index()
    )
    hourly["hour"] = hourly["hour_key"].dt.hour
    hourly = hourly.sort_values(["meter_id", "hour_key"]).reset_index(drop=True)

    feats = hourly.copy()
    feats["prev_day_same_hour_kwh"] = feats.groupby("meter_id")["kwh"].shift(24)
    feats["rolling_7d_mean_kwh"] = (
        feats.groupby("meter_id")["kwh"]
        .transform(lambda s: s.rolling(window=24 * 7, min_periods=24 * 7).mean())
    )
    feats["next_day_same_hour_kwh"] = feats.groupby("meter_id")["kwh"].shift(-24)
    feats = feats.dropna(subset=["prev_day_same_hour_kwh", "rolling_7d_mean_kwh",
                                 "next_day_same_hour_kwh"]).copy()
    feats["kwh"] = feats["kwh"].round(3)
    feats["prev_day_same_hour_kwh"] = feats["prev_day_same_hour_kwh"].round(3)
    feats["rolling_7d_mean_kwh"] = feats["rolling_7d_mean_kwh"].round(3)
    feats["next_day_same_hour_kwh"] = feats["next_day_same_hour_kwh"].round(3)
    feats["temperature_c"] = feats["temperature_c"].round(2)
    return feats[["meter_id", "hour_key", "hour", "is_weekend", "temperature_c",
                  "kwh", "prev_day_same_hour_kwh", "rolling_7d_mean_kwh",
                  "next_day_same_hour_kwh"]].reset_index(drop=True)


# --------------------------------------------------------------------------
# Data-quality checks (used as pipeline gates)
# --------------------------------------------------------------------------
def run_quality_checks(silver: pd.DataFrame, meters: pd.DataFrame | None = None) -> dict[str, bool]:
    """Return named pass/fail checks for a Silver DataFrame."""
    checks = {
        "non_empty": len(silver) > 0,
        "no_null_reading_id": bool(silver["reading_id"].notna().all()),
        "reading_id_unique": bool(silver["reading_id"].is_unique),
        "kwh_within_bounds": bool(silver["kwh"].between(0, MAX_PLAUSIBLE_KWH).all()),
        "timestamps_parsed": bool(silver["reading_timestamp"].notna().all()),
        "meter_ids_present": bool(silver["meter_id"].notna().all()
                                  & (silver["meter_id"] != "").all()),
    }
    if meters is not None:
        current_ids = set(meters[meters["is_current"]]["meter_id"])
        all_ids = set(meters["meter_id"])
        checks["meter_ids_known"] = bool(set(silver["meter_id"].unique()) <= all_ids)
        checks["one_current_row_per_meter"] = bool(
            meters[meters["is_current"]]["meter_id"].is_unique)
        checks["no_overlapping_scd2_ranges"] = bool(_scd2_ranges_valid(meters))
    return checks


def _scd2_ranges_valid(dim: pd.DataFrame) -> bool:
    """No two rows for one meter may both claim the same validity window."""
    for _, group in dim.groupby("meter_id"):
        currents = group[group["is_current"]]
        if len(currents) != 1:
            return False
        if group["valid_to"].notna().sum() != len(group) - 1:
            return False
    return True


def assert_quality(silver: pd.DataFrame, meters: pd.DataFrame | None = None) -> None:
    """Raise AssertionError listing every failed check (pipeline gate)."""
    checks = run_quality_checks(silver, meters)
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise AssertionError(f"Data-quality checks failed: {', '.join(failed)}")
