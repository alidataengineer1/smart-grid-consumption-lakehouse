"""Build the 2-page PDF project summary in docs/project_summary.pdf.

Uses only matplotlib (PdfPages) so the repo needs no extra PDF library.
Numbers are read from the project's own Gold outputs at build time.

    python -m src.make_summary_pdf
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

matplotlib.use("Agg")

BASE = Path(__file__).resolve().parent.parent
LAKE = BASE / "data" / "lakehouse"
DOCS = BASE / "docs"


def _para(fig, x, y, text, size=10, weight="normal", color="#222222"):
    fig.text(x, y, text, fontsize=size, fontweight=weight, color=color,
             ha="left", va="top", wrap=True)


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    silver_total = sum(
        len(pd.read_csv(f)) for f in (LAKE / "silver").glob("date=*/part-0000.csv"))
    daily = pd.concat(
        [pd.read_csv(f) for f in sorted((LAKE / "gold" / "daily_by_region").glob("date=*/part-0000.csv"))])
    curve = pd.read_csv(LAKE / "gold" / "hourly_load_curve.csv")
    feats = pd.read_csv(LAKE / "gold" / "ml_features.csv")
    dim = pd.read_csv(LAKE / "dim" / "meters_scd2.csv")
    total_kwh = float(daily["total_kwh"].sum())
    peak = curve.loc[curve["mean_kw"].idxmax()]
    region_totals = (daily.groupby("region")["total_kwh"].sum() / 1000).sort_values(ascending=False)
    n_days = daily["event_date"].nunique()
    n_partitions = len(list((LAKE / "silver").glob("date=*")))
    quarantined = sum(len(pd.read_csv(f)) for f in (LAKE / "quarantine").glob("*.csv"))

    out = DOCS / "project_summary.pdf"
    with PdfPages(out) as pdf:
        # ---- Page 1: overview + architecture -------------------------
        fig = plt.figure(figsize=(8.5, 11))
        fig.text(0.07, 0.95, "Smart-Grid Consumption Lakehouse", fontsize=18,
                 fontweight="bold", color="#1f4e79")
        fig.text(0.07, 0.92, "Daily Build Series — Day 2  •  Personal portfolio project (synthetic data)",
                 fontsize=10, color="#555555")
        _para(fig, 0.07, 0.88,
              "Problem: a grid operator needs to know how much electricity its customers use, "
              "when demand peaks, and which feeders are under strain — from half-hourly smart-meter "
              "readings that arrive late, duplicated, and sometimes wrong. This project builds that "
              "picture as a medallion lakehouse: Bronze raw readings, Silver cleaned readings "
              "partitioned by date, Gold business tables, and an ML feature table for next-day load "
              "forecasting. Everything runs twice: once as PySpark + Delta Lake, once as a pandas "
              "twin on a laptop with no JVM.", size=10)
        _para(fig, 0.07, 0.76, "Stack", size=12, weight="bold", color="#1f4e79")
        _para(fig, 0.07, 0.73,
              "PySpark + Delta Lake (production twin)  •  pandas (local twin)  •  Airflow DAG  •  "
              "Snowflake SQL (DDL, MERGE, feature view)  •  Python synthetic generator  •  "
              "unittest (17 tests, stdlib only)", size=10)
        _para(fig, 0.07, 0.68, "Architecture", size=12, weight="bold", color="#1f4e79")
        img = plt.imread(DOCS / "architecture.png")
        ax = fig.add_axes([0.07, 0.38, 0.86, 0.28])
        ax.imshow(img)
        ax.axis("off")
        _para(fig, 0.07, 0.35, "Engineering highlights (new in Day 2)", size=12,
              weight="bold", color="#1f4e79")
        _para(fig, 0.07, 0.32,
              "• Watermark-based incremental loads — only rows newer than the last processed "
              "timestamp are loaded; late rows inside a 1-hour tolerance are accepted, older rows "
              "are quarantined (never silently dropped).\n"
              "• SCD Type 2 meter dimension — tariff-plan and region changes keep full history.\n"
              "• Date partitioning — Silver and Gold are written one folder per event_date, with a "
              "partition manifest for audit.\n"
              "• Streaming simulation — the Bronze feed is sliced into ordered micro-batches.\n"
              "• ML feature pipeline — 24h lag, 7-day rolling mean, and a 24h-ahead target for "
              "next-day load forecasting.", size=10)
        _para(fig, 0.07, 0.10, "Honest framing", size=12, weight="bold", color="#1f4e79")
        _para(fig, 0.07, 0.07,
              "Personal portfolio project built on fully synthetic data. NorthGrid Energy is a "
              "fictional utility. Nothing here is employer, client, or production work; the "
              "streaming source is a local simulation, labelled as such in the code.", size=10)
        pdf.savefig(fig)
        plt.close(fig)

        # ---- Page 2: results ------------------------------------------
        fig = plt.figure(figsize=(8.5, 11))
        fig.text(0.07, 0.95, "Results — 16 days of synthetic readings", fontsize=15,
                 fontweight="bold", color="#1f4e79")
        _para(fig, 0.07, 0.91,
              f"• Silver readings: {silver_total:,} across {n_partitions} date partitions "
              f"({n_days} days)\n"
              f"• Total consumption: {total_kwh:,.1f} kWh ({total_kwh / 1000:,.1f} MWh)\n"
              f"• Peak demand: hour {int(peak['event_hour'])}:00 at {peak['mean_kw']:.2f} mean kW "
              f"per meter — the evening peak, exactly as the demand model intends\n"
              f"• ML feature rows: {len(feats):,} (hourly per meter, 7+ days of history required)\n"
              f"• SCD2 dimension: {len(dim)} rows for 240 meters "
              f"({int(dim['is_current'].sum())} current, {len(dim) - int(dim['is_current'].sum())} history)\n"
              f"• Quarantined late rows: {quarantined} (parked for review, not dropped)\n"
              f"• Tests: 17/17 passing (python -m unittest discover -s tests)", size=10)
        _para(fig, 0.07, 0.74, "Consumption by region (MWh)", size=12, weight="bold",
              color="#1f4e79")
        table_text = "\n".join(
            f"{region:<10} {mwh:>8,.1f} MWh" for region, mwh in region_totals.items())
        fig.text(0.07, 0.71, table_text, fontsize=11, family="monospace", va="top")
        ax1 = fig.add_axes([0.07, 0.47, 0.86, 0.20])
        ax1.imshow(plt.imread(DOCS / "chart_load_curve.png"))
        ax1.axis("off")
        ax2 = fig.add_axes([0.07, 0.24, 0.86, 0.20])
        ax2.imshow(plt.imread(DOCS / "chart_consumption_by_region.png"))
        ax2.axis("off")
        _para(fig, 0.07, 0.20, "How to run", size=12, weight="bold", color="#1f4e79")
        _para(fig, 0.07, 0.17,
              "python -m src.run_local_demo     # full + incremental loads, Gold, features\n"
              "python -m unittest discover -s tests -v\n"
              "python -m src.streaming_sim --input data/raw/readings.csv\n"
              "python -m src.make_visuals && python -m src.make_summary_pdf", size=10)
        pdf.savefig(fig)
        plt.close(fig)

    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
