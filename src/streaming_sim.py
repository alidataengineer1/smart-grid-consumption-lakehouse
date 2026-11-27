"""Simulated streaming ingestion for the smart-grid lakehouse.

This is a LOCAL SIMULATION of a streaming source, not a real Kafka
cluster: it slices a Bronze batch into ordered micro-batches the way a
streaming consumer would receive them, so the pipeline's batching,
ordering and exactly-once dedup behaviour can be exercised on a laptop.

In production the same Bronze landing zone would be fed by a real
streaming source (Kafka / Kinesis / Auto Loader); the downstream Silver
dedup on reading_id is what makes re-deliveries safe either way.

Usage:
    python -m src.streaming_sim --input data/raw/readings.csv --batch-size 5000
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd


def micro_batches(df: pd.DataFrame, batch_size: int):
    """Yield (batch_id, batch_df) slices in timestamp order."""
    ordered = df.sort_values("reading_timestamp").reset_index(drop=True)
    for i in range(0, len(ordered), batch_size):
        yield i // batch_size, ordered.iloc[i:i + batch_size]


def run_stream(input_csv: Path, out_dir: Path, batch_size: int = 5000,
               delay_seconds: float = 0.0) -> list[Path]:
    """Write each micro-batch to the Bronze streaming landing zone.

    Returns the list of batch files written. Idempotent per batch_id:
    re-running overwrites the same batch file instead of duplicating it.
    """
    df = pd.read_csv(input_csv)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for batch_id, batch in micro_batches(df, batch_size):
        path = out_dir / f"batch-{batch_id:04d}.csv"
        batch.to_csv(path, index=False)
        written.append(path)
        if delay_seconds:
            time.sleep(delay_seconds)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/raw/readings.csv")
    parser.add_argument("--out-dir", default="data/lakehouse/bronze/stream")
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--delay-seconds", type=float, default=0.0)
    args = parser.parse_args()

    written = run_stream(Path(args.input), Path(args.out_dir),
                         batch_size=args.batch_size,
                         delay_seconds=args.delay_seconds)
    print(f"Streamed {len(written)} micro-batches to {args.out_dir}")


if __name__ == "__main__":
    main()
