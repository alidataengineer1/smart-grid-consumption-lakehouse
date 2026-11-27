"""Generate the visuals committed under docs/.

Charts are built from the project's own Gold/output data (never invented
numbers): the load curve from Gold hourly_load_curve, regional totals
from Gold daily_by_region, and the forecast-feature chart from Gold
ml_features. The architecture diagram is drawn with matplotlib patches.

    python -m src.make_visuals
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

matplotlib.use("Agg")

BASE = Path(__file__).resolve().parent.parent
LAKE = BASE / "data" / "lakehouse"
DOCS = BASE / "docs"

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


def load_curve() -> Path:
    curve = pd.read_csv(LAKE / "gold" / "hourly_load_curve.csv")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.axvspan(17, 21, color="#e67e22", alpha=0.15, label="Evening peak (17:00-21:00)")
    ax.plot(curve["event_hour"], curve["mean_kw"], marker="o", linewidth=2,
            color="#1f4e79", label="Mean kW per meter")
    ax.fill_between(curve["event_hour"], curve["mean_kw"], alpha=0.12, color="#1f4e79")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Mean kW per meter")
    ax.set_title("Average load curve — demand peaks at 18:00 (evening peak)")
    ax.set_xticks(range(0, 24))
    ax.legend(loc="upper left")
    fig.tight_layout()
    out = DOCS / "chart_load_curve.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def consumption_by_region() -> Path:
    daily = pd.concat(
        [pd.read_csv(f) for f in sorted((LAKE / "gold" / "daily_by_region").glob("date=*/part-0000.csv"))]
    )
    totals = (daily.groupby("region")["total_kwh"].sum() / 1000).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#1f4e79", "#2e75b6", "#5b9bd5", "#8ea9db", "#a5a5a5"]
    ax.barh(totals.index, totals.values, color=colors)
    for i, v in enumerate(totals.values):
        ax.text(v + 2, i, f"{v:,.1f} MWh", va="center")
    ax.set_xlabel("Total consumption (MWh, 16 days)")
    ax.set_title("Total consumption by region — West leads, Central is lightest")
    ax.set_xlim(0, totals.max() * 1.2)
    fig.tight_layout()
    out = DOCS / "chart_consumption_by_region.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def forecast_features() -> Path:
    feats = pd.read_csv(LAKE / "gold" / "ml_features.csv", parse_dates=["hour_key"])
    # A residential meter (readable scale) with a full feature history.
    meter = feats[feats["meter_id"] == "MTR-00001"].tail(24 * 7)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(meter["hour_key"], meter["kwh"], linewidth=1.2, color="#1f4e79",
            label="Actual hourly kWh")
    ax.plot(meter["hour_key"], meter["rolling_7d_mean_kwh"], linewidth=2,
            color="#e67e22", label="7-day rolling mean (same hour)")
    ax.plot(meter["hour_key"], meter["prev_day_same_hour_kwh"], linewidth=1,
            color="#70ad47", alpha=0.7, label="Previous day, same hour")
    ax.set_xlabel("Date / hour")
    ax.set_ylabel("kWh per hour")
    ax.set_title("ML features for meter MTR-00001 — last 7 days (next-day forecast inputs)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    out = DOCS / "chart_forecast_features.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def architecture() -> Path:
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, title, body, color="#1f4e79"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                                    fc=color, ec="white", lw=1.5))
        ax.text(x + w / 2, y + h - 0.35, title, ha="center", va="top",
                color="white", fontsize=11, fontweight="bold")
        ax.text(x + w / 2, y + h - 0.85, body, ha="center", va="top",
                color="white", fontsize=9)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=14, color="#333333", lw=1.5))

    box(0.3, 4.3, 2.4, 1.3, "Generator", "Synthetic readings\n240 meters x 48/day", "#5b9bd5")
    box(3.2, 4.3, 2.4, 1.3, "Bronze", "Raw readings\n+ duplicates/dirty rows", "#808080")
    box(6.1, 4.3, 2.4, 1.3, "Silver (partitioned)", "Cleaned + deduped\nby event_date", "#2e75b6")
    box(9.0, 4.3, 1.7, 1.3, "DQ Gate", "9 checks\nfail = stop", "#c00000")
    box(3.2, 2.4, 2.4, 1.3, "SCD2 Dim", "Meter history\ntariff/region changes", "#70ad47")
    box(6.1, 2.4, 2.4, 1.3, "Gold", "Region / tariff /\nhourly / feeder", "#1f4e79")
    box(9.0, 2.4, 1.7, 1.3, "ML Features", "Lag + 7d rolling\n+ 24h target", "#7030a0")
    box(0.3, 2.4, 2.4, 1.3, "Streaming sim", "Micro-batches\n(batch-*.csv)", "#5b9bd5")
    box(0.3, 0.5, 2.4, 1.3, "Quarantine", "Late rows > 1h\nparked, not dropped", "#e67e22")
    box(3.2, 0.5, 5.4, 1.3, "Airflow DAG — smart_grid_lakehouse (daily 05:30)",
         "land >> bronze >> silver >> scd2\n>> quality_gate >> gold >> ml_features >> publish",
         "#404040")
    box(9.0, 0.5, 1.7, 1.3, "Snowflake SQL", "DDL + MERGE\n+ feature view", "#2e75b6")

    arrow(2.7, 4.95, 3.2, 4.95)
    arrow(5.6, 4.95, 6.1, 4.95)
    arrow(8.5, 4.95, 9.0, 4.95)
    arrow(2.7, 3.05, 3.2, 3.05)
    arrow(5.6, 3.05, 6.1, 3.05)
    arrow(8.5, 3.05, 9.0, 3.05)
    arrow(7.3, 4.3, 7.3, 3.7)
    arrow(4.4, 4.3, 4.4, 3.7)
    arrow(8.5, 4.3, 8.5, 3.7)
    ax.text(5.5, 5.85, "Smart-Grid Consumption Lakehouse — medallion architecture",
            ha="center", fontsize=13, fontweight="bold", color="#1f4e79")
    fig.tight_layout()
    out = DOCS / "architecture.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    for fn in (load_curve, consumption_by_region, forecast_features, architecture):
        print(f"Wrote {fn()}")


if __name__ == "__main__":
    main()
