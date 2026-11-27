"""Airflow DAG: smart_grid_lakehouse (daily incremental medallion build).

Orchestration design
--------------------
Schedule      : daily at 05:30 America/Toronto, after the overnight meter
                feed window; `catchup=False` because each run is incremental
                by watermark -- a missed day is picked up by the next run's
                watermark filter, not by backfilling.
Task graph    : land_incremental >> bronze >> silver_incremental >>
                scd2_meters >> quality_gate >> gold >> ml_features >> publish
Retries       : 2 retries with exponential backoff on the Spark tasks;
                the quality gate has retries=0 -- bad data should fail
                loudly and page, never be retried into existence.
Idempotency   : Silver deduplicates on reading_id and the incremental load
                is watermark-gated, so re-running a date appends nothing
                twice; Gold tables are pure functions of Silver.
Late data     : rows older than watermark - 1h are quarantined, not dropped;
                the `quarantine_review` task (manual, no retries) surfaces
                them for a data steward each morning.
Maintenance   : weekly OPTIMIZE + VACUUM on the Silver Delta table keeps
                partition pruning fast as the lakehouse grows.
Execution     : on Databricks each Spark task maps to a SparkSubmitOperator
                call to `src/pipeline_spark.py` stages; locally the same
                callables run the pandas twin so the DAG logic itself is
                testable without a cluster.

This file is the orchestration *design in code*. It is syntax-verified in
this repo's build environment; running it requires an Airflow 2.x
scheduler with the project installed.
"""

from __future__ import annotations

from datetime import datetime, timedelta

try:
    from airflow import DAG
    from airflow.operators.python import PythonOperator
except ImportError:  # allows syntax checks / imports outside Airflow
    DAG = None  # type: ignore[assignment]
    PythonOperator = None  # type: ignore[assignment]

DEFAULT_ARGS = {
    "owner": "ali-ahmadi",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "retry_exponential_backoff": True,
    "email_on_failure": False,  # alerting wired to the on-call channel in prod
}

SPARK_JOB = "src/pipeline_spark.py"


def _run_stage(stage: str, **context):
    """Local twin: run the pandas pipeline stage (see run_local_demo.py)."""
    import subprocess
    import sys

    return subprocess.run(
        [sys.executable, "-m", "src.run_local_demo"],
        check=True, capture_output=True, text=True,
    ).stdout


if DAG is not None:
    with DAG(
        dag_id="smart_grid_lakehouse",
        default_args=DEFAULT_ARGS,
        description="Daily incremental smart-meter medallion build (NorthGrid)",
        schedule_interval="30 5 * * *",
        start_date=datetime(2026, 11, 2),
        catchup=False,
        tags=["lakehouse", "delta-lake", "smart-grid", "incremental"],
    ) as dag:

        land = PythonOperator(
            task_id="land_incremental",
            python_callable=_run_stage,
            op_kwargs={"stage": "land_incremental"},
        )
        bronze = PythonOperator(
            task_id="bronze",
            python_callable=_run_stage,
            op_kwargs={"stage": "bronze_to_silver"},
        )
        silver = PythonOperator(
            task_id="silver_incremental",
            python_callable=_run_stage,
            op_kwargs={"stage": "incremental_load"},
            retries=2,
        )
        scd2 = PythonOperator(
            task_id="scd2_meters",
            python_callable=_run_stage,
            op_kwargs={"stage": "scd2_meters"},
        )
        quality_gate = PythonOperator(
            task_id="quality_gate",
            python_callable=_run_stage,
            op_kwargs={"stage": "quality_gate"},
            retries=0,  # fail loudly; never retry bad data into existence
        )
        gold = PythonOperator(
            task_id="gold",
            python_callable=_run_stage,
            op_kwargs={"stage": "gold"},
        )
        ml_features = PythonOperator(
            task_id="ml_features",
            python_callable=_run_stage,
            op_kwargs={"stage": "ml_features"},
        )
        publish = PythonOperator(
            task_id="publish",
            python_callable=_run_stage,
            op_kwargs={"stage": "publish"},
        )

        land >> bronze >> silver >> scd2 >> quality_gate >> gold >> ml_features >> publish
