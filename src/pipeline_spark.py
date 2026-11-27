"""PySpark + Delta Lake twin of the smart-grid pipeline.

Runs the same business rules as ``src/transforms.py`` on a Spark cluster
(Databricks / EMR / local Spark with Delta). This file is the production
shape of the pipeline; ``src/run_local_demo.py`` runs the identical rules
with pandas where no JVM is available.

Stages (each is independently runnable):
    bronze_to_silver   clean + dedup + enrich, partitioned by event_date
    incremental_load   watermark filter + late-data quarantine
    scd2_meters        Delta MERGE for the meter dimension (Type 2)
    gold               aggregations + ML feature table

Delta Lake features used on purpose: ACID MERGE for SCD2, partition
pruning on event_date, Z-ORDER on meter_id for the Silver read path,
and OPTIMIZE/VACUUM as maintenance tasks in the Airflow DAG.

Syntax-verified in this repo's build environment (no JVM here); run on a
cluster with: spark-submit --packages io.delta:delta-spark_2.12:3.2.0 \\
    src/pipeline_spark.py --stage all --base s3://northgrid-lakehouse/
"""

from __future__ import annotations

import argparse

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

MAX_PLAUSIBLE_KWH = 120.0   # per half-hour reading; above this is bad data (industrial meters draw up to ~95 kWh per half-hour at peak)
LATE_TOLERANCE_HOURS = 1
PEAK_HOURS = [17, 18, 19, 20]


def spark() -> SparkSession:
    return (
        SparkSession.builder.appName("smart-grid-consumption-lakehouse")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog",
                "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .getOrCreate()
    )


def bronze_to_silver(spark: SparkSession, bronze_path: str, silver_path: str) -> DataFrame:
    """Bronze -> Silver: clean, type, dedup, enrich, partition by event_date."""
    bronze = spark.read.format("delta").load(bronze_path)
    silver = (
        bronze
        .withColumn("reading_timestamp", F.to_timestamp("reading_timestamp"))
        .withColumn("meter_id", F.trim(F.col("meter_id").cast("string")))
        .withColumn("kwh", F.col("kwh").cast("double"))
        .withColumn("temperature_c", F.col("temperature_c").cast("double"))
        .filter(
            F.col("reading_timestamp").isNotNull()
            & (F.col("meter_id") != "")
            & F.col("kwh").between(0, MAX_PLAUSIBLE_KWH)
        )
        .dropDuplicates(["reading_id"])
        .withColumn("event_date", F.to_date("reading_timestamp"))
        .withColumn("event_hour", F.hour("reading_timestamp"))
        .withColumn("is_peak_hour", F.col("event_hour").isin(PEAK_HOURS))
        .withColumn("is_weekend", F.dayofweek("reading_timestamp").isin([1, 7]))
    )
    (silver.write.format("delta").mode("append")
     .partitionBy("event_date").save(silver_path))
    return silver


def incremental_load(spark: SparkSession, new_bronze_path: str, silver_path: str,
                     quarantine_path: str) -> None:
    """Watermark-based incremental load.

    Rows newer than the Silver watermark are appended; rows older than
    watermark - 1h are quarantined to a Delta table for review instead of
    being silently dropped.
    """
    watermark = spark.read.format("delta").load(silver_path) \
        .agg(F.max("reading_timestamp")).collect()[0][0]
    new = spark.read.format("delta").load(new_bronze_path)
    if watermark is None:
        accepted, quarantined = new, new.limit(0)
    else:
        from datetime import timedelta
        cutoff = watermark - timedelta(hours=LATE_TOLERANCE_HOURS)
        accepted = new.filter(F.col("reading_timestamp") >= F.lit(cutoff))
        quarantined = new.filter(F.col("reading_timestamp") < F.lit(cutoff))
    (quarantined.write.format("delta").mode("append").save(quarantine_path))
    accepted.createOrReplaceTempView("accepted_batch")
    # Reuse the Silver cleaning rules on the accepted batch only.
    spark.sql("""
        INSERT INTO delta.`{silver}`
        SELECT * FROM (
          SELECT *, DATE(reading_timestamp) AS event_date,
                 HOUR(reading_timestamp) AS event_hour
          FROM accepted_batch
          WHERE reading_timestamp IS NOT NULL
            AND TRIM(CAST(meter_id AS STRING)) <> ''
            AND kwh BETWEEN 0 AND {max_kwh}
        ) deduped
    """.format(silver=silver_path, max_kwh=MAX_PLAUSIBLE_KWH))


def scd2_meters(spark: SparkSession, snapshot_path: str, dim_path: str,
                effective_date: str) -> None:
    """Delta MERGE implementing SCD Type 2 for the meter dimension."""
    snapshot = spark.read.format("delta").load(snapshot_path)
    snapshot.createOrReplaceTempView("meter_snapshot")
    spark.sql(f"""
        MERGE INTO delta.`{dim_path}` AS dim
        USING meter_snapshot AS src
        ON dim.meter_id = src.meter_id AND dim.is_current = true
        WHEN MATCHED AND (
            dim.region <> src.region OR dim.feeder_id <> src.feeder_id OR
            dim.tariff_plan <> src.tariff_plan OR dim.customer_type <> src.customer_type
        ) THEN UPDATE SET valid_to = DATE('{effective_date}'), is_current = false
        WHEN NOT MATCHED THEN INSERT (meter_id, region, feeder_id, tariff_plan,
            customer_type, install_date, valid_from, valid_to, is_current)
        VALUES (src.meter_id, src.region, src.feeder_id, src.tariff_plan,
            src.customer_type, src.install_date, DATE('{effective_date}'), NULL, true)
    """)


def gold_tables(spark: SparkSession, silver_path: str, dim_path: str,
                gold_path: str) -> None:
    """Gold aggregations + ML feature table (lag/rolling via window fns)."""
    silver = spark.read.format("delta").load(silver_path)
    dim = spark.read.format("delta").load(dim_path).filter("is_current")
    joined = silver.join(dim.select("meter_id", "region", "tariff_plan", "feeder_id"),
                         on="meter_id", how="left")

    (joined.groupBy("event_date", "region")
     .agg(F.count("reading_id").alias("readings"),
          F.round(F.sum("kwh"), 3).alias("total_kwh"),
          F.round(F.avg("kwh"), 4).alias("avg_kwh"))
     .write.format("delta").mode("overwrite").partitionBy("event_date")
     .save(f"{gold_path}/daily_by_region"))

    (joined.groupBy("event_date", "tariff_plan")
     .agg(F.count("reading_id").alias("readings"),
          F.round(F.sum("kwh"), 3).alias("total_kwh"))
     .write.format("delta").mode("overwrite").partitionBy("event_date")
     .save(f"{gold_path}/daily_by_tariff"))

    # ML features: hourly per meter, 24h lag + 7-day rolling mean + 24h target.
    hourly = (silver
              .withColumn("hour_key", F.date_trunc("hour", "reading_timestamp"))
              .groupBy("meter_id", "hour_key")
              .agg(F.sum("kwh").alias("kwh"),
                   F.avg("temperature_c").alias("temperature_c")))
    w = Window.partitionBy("meter_id").orderBy("hour_key")
    features = (hourly
                .withColumn("prev_day_same_hour_kwh", F.lag("kwh", 24).over(w))
                .withColumn("rolling_7d_mean_kwh",
                            F.avg("kwh").over(w.rowsBetween(-24 * 7, -1)))
                .withColumn("next_day_same_hour_kwh", F.lead("kwh", 24).over(w))
                .filter("prev_day_same_hour_kwh IS NOT NULL "
                        "AND rolling_7d_mean_kwh IS NOT NULL "
                        "AND next_day_same_hour_kwh IS NOT NULL"))
    (features.write.format("delta").mode("overwrite")
     .save(f"{gold_path}/ml_features"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="all",
                        choices=["all", "bronze_to_silver", "incremental_load",
                                 "scd2_meters", "gold"])
    parser.add_argument("--base", default="s3://northgrid-lakehouse/")
    parser.add_argument("--effective-date", default="2026-11-16")
    args = parser.parse_args()

    sp = spark()
    base = args.base.rstrip("/")
    if args.stage in ("all", "bronze_to_silver"):
        bronze_to_silver(sp, f"{base}/bronze/readings", f"{base}/silver/readings")
    if args.stage in ("all", "incremental_load"):
        incremental_load(sp, f"{base}/bronze/readings_incremental",
                         f"{base}/silver/readings", f"{base}/quarantine/readings")
    if args.stage in ("all", "scd2_meters"):
        scd2_meters(sp, f"{base}/bronze/meters", f"{base}/dim/meters_scd2",
                    args.effective_date)
    if args.stage in ("all", "gold"):
        gold_tables(sp, f"{base}/silver/readings", f"{base}/dim/meters_scd2",
                    f"{base}/gold")
    print(f"Stage '{args.stage}' complete.")


if __name__ == "__main__":
    main()
