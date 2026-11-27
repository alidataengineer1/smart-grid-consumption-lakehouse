-- 03: Gold models + ML feature view (pure functions of Silver).
-- Rebuilt daily after the incremental load; dashboards read these tables.

-- Daily consumption by region.
CREATE OR REPLACE TABLE NORTHGRID.LAKEHOUSE.GOLD_DAILY_BY_REGION AS
SELECT
    s.event_date,
    d.region,
    COUNT(*) AS readings,
    ROUND(SUM(s.kwh), 3) AS total_kwh,
    ROUND(AVG(s.kwh), 4) AS avg_kwh,
    ROUND(MAX(s.kwh), 3) AS max_kwh
FROM NORTHGRID.LAKEHOUSE.SILVER_READINGS s
LEFT JOIN NORTHGRID.LAKEHOUSE.DIM_METERS_SCD2 d
       ON s.meter_id = d.meter_id AND d.is_current = TRUE
GROUP BY s.event_date, d.region;

-- Daily consumption by tariff plan.
CREATE OR REPLACE TABLE NORTHGRID.LAKEHOUSE.GOLD_DAILY_BY_TARIFF AS
SELECT
    s.event_date,
    d.tariff_plan,
    COUNT(*) AS readings,
    ROUND(SUM(s.kwh), 3) AS total_kwh,
    ROUND(AVG(s.kwh), 4) AS avg_kwh
FROM NORTHGRID.LAKEHOUSE.SILVER_READINGS s
LEFT JOIN NORTHGRID.LAKEHOUSE.DIM_METERS_SCD2 d
       ON s.meter_id = d.meter_id AND d.is_current = TRUE
GROUP BY s.event_date, d.tariff_plan;

-- Hourly load curve (mean kW per meter) -- the shape of demand.
CREATE OR REPLACE TABLE NORTHGRID.LAKEHOUSE.GOLD_HOURLY_LOAD_CURVE AS
SELECT
    event_hour,
    is_peak_hour,
    COUNT(DISTINCT meter_id) AS meters,
    ROUND(AVG(kwh * 2), 3) AS mean_kw,
    ROUND(SUM(kwh), 3) AS total_kwh
FROM NORTHGRID.LAKEHOUSE.SILVER_READINGS
GROUP BY event_hour, is_peak_hour;

-- Daily peak demand per feeder -- the table a grid planner reads.
CREATE OR REPLACE TABLE NORTHGRID.LAKEHOUSE.GOLD_PEAK_DEMAND_BY_FEEDER AS
SELECT
    s.event_date,
    d.feeder_id,
    ROUND(SUM(s.kwh), 3) AS total_kwh,
    ROUND(MAX(s.kwh * 2), 3) AS peak_kw,
    ROUND(AVG(s.kwh * 2), 3) AS mean_kw,
    COUNT(DISTINCT s.meter_id) AS meters
FROM NORTHGRID.LAKEHOUSE.SILVER_READINGS s
LEFT JOIN NORTHGRID.LAKEHOUSE.DIM_METERS_SCD2 d
       ON s.meter_id = d.meter_id AND d.is_current = TRUE
GROUP BY s.event_date, d.feeder_id;

-- ML feature view: hourly per-meter features for next-day load forecasting.
-- LAG(kwh, 24) = same hour yesterday; 7-day rolling mean over the same
-- hour; LEAD(kwh, 24) = the target (next day, same hour).
CREATE OR REPLACE VIEW NORTHGRID.LAKEHOUSE.FEATURES_LOAD_FORECAST AS
WITH hourly AS (
    SELECT
        meter_id,
        DATE_TRUNC('hour', reading_timestamp) AS hour_key,
        HOUR(reading_timestamp) AS hour,
        SUM(kwh) AS kwh,
        AVG(temperature_c) AS temperature_c
    FROM NORTHGRID.LAKEHOUSE.SILVER_READINGS
    GROUP BY meter_id, hour_key, hour
)
SELECT
    meter_id,
    hour_key,
    hour,
    temperature_c,
    kwh,
    LAG(kwh, 24) OVER (PARTITION BY meter_id ORDER BY hour_key)
        AS prev_day_same_hour_kwh,
    AVG(kwh) OVER (PARTITION BY meter_id ORDER BY hour_key
                   ROWS BETWEEN 168 PRECEDING AND 1 PRECEDING)
        AS rolling_7d_mean_kwh,
    LEAD(kwh, 24) OVER (PARTITION BY meter_id ORDER BY hour_key)
        AS next_day_same_hour_kwh
FROM hourly;
