-- 02: Incremental load + SCD Type 2 (runs daily after the meter feed).
-- Watermark = max reading_timestamp already in Silver. Late rows older
-- than watermark - 1h go to quarantine instead of being silently dropped.

-- a) Quarantine the too-late rows first (audit trail, never dropped).
INSERT INTO NORTHGRID.LAKEHOUSE.QUARANTINE_READINGS
    (reading_id, meter_id, reading_timestamp, kwh, quarantine_reason)
SELECT reading_id, meter_id, reading_timestamp, kwh,
       'late_arrival_beyond_1h_tolerance'
FROM NORTHGRID.LAKEHOUSE.BRONZE_READINGS b
WHERE b.reading_timestamp < (
    SELECT DATEADD(hour, -1, MAX(reading_timestamp))
    FROM NORTHGRID.LAKEHOUSE.SILVER_READINGS
);

-- b) Incremental Silver append: only rows at/after the tolerance cutoff,
--    cleaned and deduplicated on reading_id (retry-safe).
INSERT INTO NORTHGRID.LAKEHOUSE.SILVER_READINGS
SELECT
    reading_id,
    TRIM(meter_id) AS meter_id,
    reading_timestamp,
    kwh,
    temperature_c,
    DATE(reading_timestamp) AS event_date,
    HOUR(reading_timestamp) AS event_hour,
    HOUR(reading_timestamp) IN (17, 18, 19, 20) AS is_peak_hour,
    DAYOFWEEK(reading_timestamp) IN (0, 6) AS is_weekend
FROM NORTHGRID.LAKEHOUSE.BRONZE_READINGS b
WHERE b.reading_timestamp >= (
        SELECT DATEADD(hour, -1, MAX(reading_timestamp))
        FROM NORTHGRID.LAKEHOUSE.SILVER_READINGS
    )
  AND b.reading_timestamp IS NOT NULL
  AND TRIM(b.meter_id) <> ''
  AND b.kwh BETWEEN 0 AND 120
  AND NOT EXISTS (
        SELECT 1 FROM NORTHGRID.LAKEHOUSE.SILVER_READINGS s
        WHERE s.reading_id = b.reading_id
    )
  AND NOT EXISTS (
        SELECT 1 FROM NORTHGRID.LAKEHOUSE.QUARANTINE_READINGS q
        WHERE q.reading_id = b.reading_id
    );

-- c) Advance the watermark.
MERGE INTO NORTHGRID.LAKEHOUSE.LOAD_STATE t
USING (SELECT 'smart_grid' AS pipeline,
              MAX(reading_timestamp) AS watermark
       FROM NORTHGRID.LAKEHOUSE.SILVER_READINGS) s
ON t.pipeline = s.pipeline
WHEN MATCHED THEN UPDATE SET watermark = s.watermark, updated_at = CURRENT_TIMESTAMP()
WHEN NOT MATCHED THEN INSERT (pipeline, watermark)
     VALUES (s.pipeline, s.watermark);

-- d) SCD Type 2 merge for the meter dimension (staged snapshot in
--    METERS_SNAPSHOT, refreshed from the meter registry each morning).
MERGE INTO NORTHGRID.LAKEHOUSE.DIM_METERS_SCD2 dim
USING NORTHGRID.LAKEHOUSE.METERS_SNAPSHOT src
ON dim.meter_id = src.meter_id AND dim.is_current = TRUE
WHEN MATCHED AND (
    dim.region <> src.region OR dim.feeder_id <> src.feeder_id OR
    dim.tariff_plan <> src.tariff_plan OR dim.customer_type <> src.customer_type
) THEN UPDATE SET valid_to = CURRENT_DATE(), is_current = FALSE
WHEN NOT MATCHED THEN INSERT
    (meter_id, region, feeder_id, tariff_plan, customer_type,
     install_date, valid_from, valid_to, is_current)
VALUES
    (src.meter_id, src.region, src.feeder_id, src.tariff_plan, src.customer_type,
     src.install_date, CURRENT_DATE(), NULL, TRUE);
