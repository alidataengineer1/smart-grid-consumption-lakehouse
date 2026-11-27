# Smart-Grid Consumption Lakehouse

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PySpark](https://img.shields.io/badge/PySpark-3.5-orange)
![Delta Lake](https://img.shields.io/badge/Delta%20Lake-3.2-green)
![Airflow](https://img.shields.io/badge/Apache%20Airflow-2.8-red)
![Snowflake](https://img.shields.io/badge/Snowflake-SQL-29B5E8)
![Tests](https://img.shields.io/badge/tests-18%2F18%20passing-brightgreen)
![Data](https://img.shields.io/badge/data-100%25%20synthetic-lightgrey)

> **Daily Build Series — Day 2.** One real data project every day until I'm hired.

## The story

Every evening, somewhere between 5 and 9 p.m., a power grid holds its breath. Millions of people come home, switch on lights, cook dinner, charge cars — and demand spikes. A grid operator that can't see that spike coming buys expensive peak power, overloads feeders, and risks outages. One that *can* see it plans ahead.

This project builds the data platform that makes that visibility possible: a **medallion lakehouse for half-hourly smart-meter readings** from a fictional utility, NorthGrid Energy. It ingests raw readings, cleans them, tracks how meters change over time, and produces the tables a grid planner actually reads — daily consumption by region, peak demand by feeder, and an ML feature table for next-day load forecasting.

**All data is synthetic.** NorthGrid Energy does not exist; every reading, meter, temperature, and tariff plan is randomly generated. What is real is the engineering: the pipeline patterns here — watermark-based incremental loads, SCD Type 2 dimensions, date partitioning, data-quality gates, streaming simulation — are the same patterns used in production lakehouses.

## What it demonstrates

- **Medallion architecture** (Bronze → Silver → Gold) in PySpark + Delta Lake, with an identical pandas twin that runs on any laptop with no JVM
- **Watermark-based incremental loads** — only rows newer than the last processed timestamp are loaded; late rows inside a 1-hour tolerance are accepted, older rows are quarantined (never silently dropped)
- **SCD Type 2 dimension** — when a meter changes tariff plan or region, history is preserved instead of overwritten
- **Date partitioning** — Silver and Gold are written one folder per `event_date`, with a partition manifest; partitioned writes merge instead of overwriting (a late batch for an already-loaded date adds rows, it never wipes the day)
- **Streaming simulation** — the Bronze feed is sliced into ordered micro-batches, the way a real streaming consumer would receive it
- **ML feature pipeline** — 24-hour lag, 7-day rolling mean, and a 24-hour-ahead target for next-day load forecasting
- **Data-quality gates** — 9 named checks; if any fail, the DAG stops before Gold is published
- **Snowflake modelling** — DDL, incremental MERGE, SCD2 MERGE, and a feature view in `sql/snowflake/`

## Architecture

```mermaid
flowchart LR
    GEN[Synthetic generator<br/>240 meters × 48/day] --> BRZ[Bronze<br/>raw readings]
    BRZ --> SLV[Silver — partitioned<br/>cleaned + deduped]
    SLV --> DQ{DQ gate<br/>9 checks}
    DQ --> GLD[Gold<br/>region / tariff / hourly / feeder]
    GLD --> ML[ML features<br/>lag + 7d rolling + target]
    SLV --> SCD[SCD2 dim<br/>meter history]
    SCD --> GLD
    BRZ --> Q[Quarantine<br/>late rows > 1h]
    AIR[Airflow DAG — daily 05:30] -. orchestrates .-> BRZ
```

![Architecture diagram](docs/architecture.png)

## Data Engineering & Orchestration

The pipeline is orchestrated by the Airflow DAG in `dags/smart_grid_lakehouse_dag.py`:

```
land_incremental >> bronze >> silver_incremental >> scd2_meters
    >> quality_gate >> gold >> ml_features >> publish
```

| Design choice | Why it matters |
|---|---|
| Watermark-based incremental load | Each daily run processes only new rows; a missed day is picked up by the next run, not by backfilling |
| 1-hour late-arrival tolerance | Meters report late; rows inside the tolerance are accepted, older rows go to quarantine for a steward to review |
| SCD Type 2 via Delta MERGE | A tariff change creates a new version and closes the old one — consumption history stays attributable to the right plan |
| Partition by `event_date` | Queries prune to the dates they need; the manifest in `_state/partitions.json` makes every partition auditable |
| DQ gate with `retries=0` | Bad data fails loudly and pages; it is never retried into existence |
| Idempotent by design | Silver dedups on `reading_id`; re-running a date appends nothing twice |

The same stages exist as a PySpark + Delta Lake job (`src/pipeline_spark.py`) and as Snowflake SQL (`sql/snowflake/`).

## Results — 16 days of synthetic readings

Generated with `python -m src.run_local_demo` (full 14-day load + 2-day incremental load):

| Metric | Value |
|---|---|
| Bronze readings (full + incremental) | 186,364 |
| Silver readings after cleaning | **181,415** across 16 date partitions |
| Duplicates / dirty rows removed | 4,767 |
| Late rows quarantined | 182 |
| Total consumption | **540,371.5 kWh (540.4 MWh)** |
| Peak demand | **18:00, 10.35 mean kW per meter** |
| ML feature rows | 46,300 |
| SCD2 dimension rows | 259 (240 current + 19 history) |
| Tests | **18/18 passing** |

### Consumption by region (MWh)

| Region | Total MWh |
|---|---|
| West | 142.14 |
| East | 123.68 |
| North | 111.46 |
| Lakeside | 89.35 |
| Central | 73.74 |

![Consumption by region](docs/chart_consumption_by_region.png)

### Load curve — demand peaks at 18:00

![Load curve](docs/chart_load_curve.png)

### Forecast features — one meter, last 7 days

![Forecast features](docs/chart_forecast_features.png)

### Peak demand by feeder (top 3 feeder-days)

| Date | Feeder | Peak kW | Total kWh |
|---|---|---|---|
| 2026-11-03 | FDR-04 | 191.35 | 2,179.75 |
| 2026-11-11 | FDR-09 | 172.97 | 6,200.87 |
| 2026-11-02 | FDR-04 | 171.97 | 2,227.10 |

A 2-page PDF summary with the same results lives at [`docs/project_summary.pdf`](docs/project_summary.pdf).

## Project structure

```
smart-grid-consumption-lakehouse/
├── README.md
├── requirements.txt
├── src/
│   ├── generate_data.py      # synthetic meters + readings (dirty rows, late rows)
│   ├── transforms.py         # Bronze→Silver, incremental watermark, SCD2,
│   │                         # partitioning, Gold aggs, ML features, DQ checks
│   ├── pipeline_spark.py     # PySpark + Delta Lake twin (production shape)
│   ├── streaming_sim.py      # simulated micro-batch streaming into Bronze
│   ├── run_local_demo.py     # full + incremental loads, Gold, features
│   ├── make_visuals.py       # charts + architecture diagram from Gold data
│   └── make_summary_pdf.py   # 2-page PDF summary
├── dags/
│   └── smart_grid_lakehouse_dag.py   # Airflow DAG (daily 05:30)
├── sql/snowflake/
│   ├── 01_ddl.sql            # Bronze/Silver/Dim/Quarantine/State tables
│   ├── 02_incremental_scd2.sql  # watermark load + SCD2 MERGE
│   └── 03_gold_and_features.sql # Gold tables + ML feature view
├── tests/
│   └── test_transforms.py    # 18 tests (unittest, stdlib only)
├── docs/
│   ├── architecture.png
│   ├── chart_load_curve.png
│   ├── chart_consumption_by_region.png
│   ├── chart_forecast_features.png
│   └── project_summary.pdf
└── data/lakehouse/            # generated outputs (gitignored raw + bronze)
    ├── silver/date=YYYY-MM-DD/part-0000.csv
    ├── gold/{daily_by_region,daily_by_tariff,hourly_load_curve,
    │         peak_demand_by_feeder,ml_features}.csv
    ├── dim/meters_scd2.csv
    ├── quarantine/quarantine_incremental.csv
    └── _state/{watermark,partitions}.json
```

## How to run

```bash
# Full pipeline: full load + incremental load + Gold + ML features
python -m src.run_local_demo

# Tests (standard library only — no pytest needed)
python -m unittest discover -s tests -v

# Streaming simulation (slices the raw feed into micro-batches)
python -m src.generate_data --out data/raw/readings.csv --meters-out data/raw/meters.csv
python -m src.streaming_sim --input data/raw/readings.csv --batch-size 20000

# Regenerate charts and the PDF summary
python -m src.make_visuals
python -m src.make_summary_pdf
```

On a Spark cluster instead:

```bash
spark-submit --packages io.delta:delta-spark_2.12:3.2.0 \
    src/pipeline_spark.py --stage all --base s3://northgrid-lakehouse/
```

## How Day 2 outdoes Day 1

Day 1 ([toronto-transit-delay-lakehouse](https://github.com/alidataengineer1/toronto-transit-delay-lakehouse)) was a single full-load medallion pipeline with 6 tests. Day 2 adds everything a real pipeline needs after day one: **incremental loads with a watermark**, **SCD Type 2 history**, **date partitioning with an audit manifest**, a **streaming simulation**, an **ML feature pipeline**, a **Snowflake SQL twin**, **3 charts instead of 2**, and **18 tests instead of 6** — including a regression test for a partition-overwrite bug found during this build (a late batch for an already-loaded date used to wipe that day's Silver partition; partitioned writes now merge).

## Honest framing

This is a **personal portfolio project built on fully synthetic data** to demonstrate production data-engineering patterns. NorthGrid Energy is fictional. It is not employer work, client work, or a production deployment, and the streaming source is a local simulation, labelled as such in the code.
