"""Synthetic smart-meter consumption generator for a fictional utility.

Generates clearly SYNTHETIC half-hourly electricity readings for
"NorthGrid Energy", a fictional utility that does not exist. The regions,
tariff plans and feeders are invented; every row is randomly generated --
this is not real consumption data and was not collected from any
operational system.

The generator deliberately injects the mess real metering pipelines see:
duplicate re-deliveries, negative / impossible readings, missing meter
ids, bad timestamps and stray whitespace, so the Silver cleaning layer
has something realistic to clean. It also produces:

* a meter-dimension snapshot (tariff plan / region per meter) -- a later
  snapshot changes some meters, which drives the SCD Type 2 demo;
* an *incremental* batch (days 15-16) including a handful of late-arriving
  rows from days 13-14, so the pipeline can show watermark-based
  incremental loading and late-data quarantine.

Usage:
    python -m src.generate_data --days 14 --out data/raw/readings.csv
    python -m src.generate_data --incremental --days 2 --start 2026-11-16 \
        --out data/raw/readings_incremental.csv
"""

from __future__ import annotations

import argparse
import random
from datetime import date, datetime, timedelta

import pandas as pd

REGIONS = ["North", "East", "West", "Central", "Lakeside"]
TARIFF_PLANS = ["RES_STANDARD", "RES_TOU", "COM_SMALL", "IND_LARGE"]
TARIFF_WEIGHTS = [0.45, 0.30, 0.18, 0.07]

# Mean half-hourly kWh by tariff plan (a large industrial meter draws far
# more than a home; the numbers below are synthetic modelling choices).
BASE_LOAD = {"RES_STANDARD": 0.55, "RES_TOU": 0.50, "COM_SMALL": 4.2, "IND_LARGE": 38.0}
FEEDERS = [f"FDR-{i:02d}" for i in range(1, 13)]

PEAK_HOURS = {17, 18, 19, 20}  # evening peak
MAX_PLAUSIBLE_KWH = 120.0   # per half-hour reading; above this is bad data (industrial meters draw up to ~95 kWh per half-hour at peak)


def _temperature_c(region: str, ts: datetime, rng: random.Random) -> float:
    """Synthetic hourly temperature: cold nights, mild afternoons."""
    day_of_year = ts.timetuple().tm_yday
    seasonal = 4.0 + 6.0 * __import__("math").sin(2 * __import__("math").pi * (day_of_year - 80) / 365)
    diurnal = 3.5 * __import__("math").sin(2 * __import__("math").pi * (ts.hour - 9) / 24)
    region_offset = {"North": -2.5, "East": 0.5, "West": 1.0, "Central": 0.0, "Lakeside": -1.0}[region]
    return round(seasonal + diurnal + region_offset + rng.gauss(0, 1.2), 1)


def _expected_kwh(plan: str, ts: datetime, temp_c: float, rng: random.Random) -> float:
    """Synthetic demand model: diurnal curve + temperature + weekend dip."""
    base = BASE_LOAD[plan]
    hour = ts.hour + ts.minute / 60.0
    # Morning bump, deep evening peak, quiet overnight.
    curve = 0.55 + 0.35 * __import__("math").exp(-((hour - 8) ** 2) / 6.0) \
        + 0.85 * __import__("math").exp(-((hour - 18.5) ** 2) / 5.0)
    weekend = 0.82 if ts.weekday() >= 5 and plan.startswith("COM") else 1.0
    # Cold snaps push heating load up; hot afternoons push cooling up.
    temp_effect = 1.0 + max(0.0, (2.0 - temp_c)) * 0.03 + max(0.0, (temp_c - 24.0)) * 0.02
    value = base * curve * weekend * temp_effect * rng.lognormvariate(0, 0.18)
    return round(max(0.01, value), 3)


def generate_meters(n_meters: int = 240, seed: int = 42) -> pd.DataFrame:
    """Return the meter dimension snapshot (one row per meter)."""
    rng = random.Random(seed)
    rows = []
    for i in range(n_meters):
        plan = rng.choices(TARIFF_PLANS, weights=TARIFF_WEIGHTS)[0]
        rows.append({
            "meter_id": f"MTR-{i + 1:05d}",
            "region": rng.choice(REGIONS),
            "feeder_id": rng.choice(FEEDERS),
            "tariff_plan": plan,
            "install_date": (date(2021, 1, 1) + timedelta(days=rng.randrange(0, 1500))).isoformat(),
            "customer_type": {"RES_STANDARD": "residential", "RES_TOU": "residential",
                              "COM_SMALL": "commercial", "IND_LARGE": "industrial"}[plan],
        })
    return pd.DataFrame(rows)


def generate_readings(meters: pd.DataFrame, start: datetime, days: int,
                      seed: int = 42, dirty_fraction: float = 0.02,
                      late_rows: int = 0, id_start: int = 0) -> pd.DataFrame:
    """Return synthetic half-hourly readings for ``days`` from ``start``.

    ``late_rows`` (only meaningful for incremental batches) adds rows
    timestamped *before* ``start`` -- late arrivals from earlier days.
    ``id_start`` offsets the reading_id counter so separate batches never
    reuse ids (a real meter feed has globally unique reading ids).
    """
    rng = random.Random(seed)
    meter_ids = meters["meter_id"].tolist()
    plan_of = dict(zip(meters["meter_id"], meters["tariff_plan"]))
    region_of = dict(zip(meters["meter_id"], meters["region"]))

    records = []
    rid = id_start
    for d in range(days):
        day = start + timedelta(days=d)
        for meter in meter_ids:
            plan = plan_of[meter]
            for half in range(48):
                ts = day + timedelta(minutes=30 * half)
                temp = _temperature_c(region_of[meter], ts, rng)
                rid += 1
                records.append({
                    "reading_id": f"RDG-{rid:08d}",
                    "meter_id": meter,
                    "reading_timestamp": ts.isoformat(),
                    "kwh": _expected_kwh(plan, ts, temp, rng),
                    "temperature_c": temp,
                })

    # Late-arriving rows: timestamped up to 2 days before the batch start.
    for _ in range(late_rows):
        meter = rng.choice(meter_ids)
        ts = start - timedelta(days=rng.choice([0, 1]), hours=rng.randrange(0, 12),
                               minutes=rng.choice([0, 30]))
        temp = _temperature_c(region_of[meter], ts, rng)
        rid += 1
        records.append({
            "reading_id": f"RDG-{rid:08d}",
            "meter_id": meter,
            "reading_timestamp": ts.isoformat(),
            "kwh": _expected_kwh(plan_of[meter], ts, temp, rng),
            "temperature_c": temp,
        })

    df = pd.DataFrame.from_records(records)

    # Inject duplicates (same reading_id re-delivered, as with meter retries).
    n_dup = max(1, int(len(df) * 0.01))
    dups = df.sample(n=n_dup, random_state=seed)
    df = pd.concat([df, dups], ignore_index=True)

    # Inject dirty rows for Silver to reject/repair.
    n_dirty = int(len(df) * dirty_fraction)
    if n_dirty:
        idx = df.sample(n=n_dirty, random_state=seed + 1).index
        for j, i in enumerate(idx):
            kind = j % 5
            if kind == 0:
                df.loc[i, "kwh"] = -round(rng.uniform(0.5, 5.0), 3)  # impossible
            elif kind == 1:
                df.loc[i, "kwh"] = round(rng.uniform(150.0, 400.0), 3)  # implausible spike
            elif kind == 2:
                df.loc[i, "meter_id"] = None                            # missing meter
            elif kind == 3:
                df.loc[i, "reading_timestamp"] = "not-a-timestamp"     # bad timestamp
            else:
                df.loc[i, "meter_id"] = "  " + str(df.loc[i, "meter_id"]) + " "
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def evolve_meters(meters: pd.DataFrame, seed: int = 7,
                  change_fraction: float = 0.08) -> pd.DataFrame:
    """Return a new meter snapshot with some tariff plans / regions changed.

    Used to demonstrate SCD Type 2: a meter that switches tariff plan
    keeps its history instead of being overwritten.
    """
    rng = random.Random(seed)
    out = meters.copy()
    n_change = max(1, int(len(out) * change_fraction))
    idx = out.sample(n=n_change, random_state=seed).index
    for i in idx:
        if rng.random() < 0.7:
            current = out.loc[i, "tariff_plan"]
            choices = [p for p in TARIFF_PLANS if p != current]
            out.loc[i, "tariff_plan"] = rng.choice(choices)
        else:
            current = out.loc[i, "region"]
            choices = [r for r in REGIONS if r != current]
            out.loc[i, "region"] = rng.choice(choices)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meters", type=int, default=240)
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start", default="2026-11-02")
    parser.add_argument("--incremental", action="store_true",
                        help="generate an incremental batch with late rows")
    parser.add_argument("--late-rows", type=int, default=200)
    parser.add_argument("--id-start", type=int, default=0)
    parser.add_argument("--out", default="data/raw/readings.csv")
    parser.add_argument("--meters-out", default="data/raw/meters.csv")
    args = parser.parse_args()

    start = datetime.fromisoformat(args.start)
    meters = generate_meters(n_meters=args.meters, seed=args.seed)
    readings = generate_readings(
        meters, start, args.days, seed=args.seed,
        late_rows=args.late_rows if args.incremental else 0,
        id_start=args.id_start,
    )
    readings.to_csv(args.out, index=False)
    meters.to_csv(args.meters_out, index=False)
    print(f"Wrote {len(readings):,} synthetic readings to {args.out}")
    print(f"Wrote {len(meters):,} meters to {args.meters_out}")


if __name__ == "__main__":
    main()
