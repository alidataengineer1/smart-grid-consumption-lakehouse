-- Snowflake modelling for the smart-grid consumption lakehouse.
-- Mirrors the PySpark/pandas pipeline: Bronze landing, Silver cleaning,
-- SCD Type 2 meter dimension, Gold aggregations and the ML feature view.
-- All data is synthetic (see src/generate_data.py); run against a
-- Snowflake trial/dev warehouse with the sample CSVs loaded to stages.

-- 01: DDL -----------------------------------------------------------------
CREATE DATABASE IF NOT EXISTS NORTHGRID;
CREATE SCHEMA IF NOT EXISTS NORTHGRID.LAKEHOUSE;

CREATE OR REPLACE TABLE NORTHGRID.LAKEHOUSE.BRONZE_READINGS (
    reading_id      VARCHAR,
    meter_id        VARCHAR,
    reading_timestamp TIMESTAMP_NTZ,
    kwh             FLOAT,
    temperature_c   FLOAT,
    _loaded_at      TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP()
);

CREATE OR REPLACE TABLE NORTHGRID.LAKEHOUSE.SILVER_READINGS (
    reading_id      VARCHAR,
    meter_id        VARCHAR,
    reading_timestamp TIMESTAMP_NTZ,
    kwh             FLOAT,
    temperature_c   FLOAT,
    event_date      DATE,
    event_hour      NUMBER,
    is_peak_hour    BOOLEAN,
    is_weekend      BOOLEAN
) CLUSTER BY (event_date, meter_id);  -- partitioning equivalent: prune by date

CREATE OR REPLACE TABLE NORTHGRID.LAKEHOUSE.DIM_METERS_SCD2 (
    meter_sk        NUMBER AUTOINCREMENT,
    meter_id        VARCHAR,
    region          VARCHAR,
    feeder_id       VARCHAR,
    tariff_plan     VARCHAR,
    customer_type   VARCHAR,
    install_date    DATE,
    valid_from      DATE,
    valid_to        DATE,
    is_current      BOOLEAN
);

CREATE OR REPLACE TABLE NORTHGRID.LAKEHOUSE.QUARANTINE_READINGS (
    reading_id      VARCHAR,
    meter_id        VARCHAR,
    reading_timestamp TIMESTAMP_NTZ,
    kwh             FLOAT,
    quarantine_reason VARCHAR,
    quarantined_at  TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP()
);

CREATE OR REPLACE TABLE NORTHGRID.LAKEHOUSE.LOAD_STATE (
    pipeline        VARCHAR,
    watermark       TIMESTAMP_NTZ,
    updated_at      TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP()
);
