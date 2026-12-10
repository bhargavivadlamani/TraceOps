# Databricks notebook source
import os
import sys

from pyspark.sql import functions as F

# Make the repo's src/ importable (notebook cwd is notebooks/ in a Databricks Git folder)
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "..", "src")))
from traceops.silver import SILVER_COLUMNS, model_name_from_source, split_good_bad, transform_traces

CATALOG = "bootcamp_students"
BRONZE = f"{CATALOG}.vadlamani_bronze.toucan_raw"
SILVER_TRACE = f"{CATALOG}.vadlamani_silver.toucan_trace"
QUARANTINE = f"{CATALOG}.vadlamani_silver.quarantine"

# Read Bronze
df_bronze = spark.table(BRONZE)
bronze_count = df_bronze.count()

# Incremental: only process rows not already in Silver
silver_exists = spark.catalog.tableExists(SILVER_TRACE)

if silver_exists:
    df_bronze_keyed = df_bronze.withColumn("model_name", model_name_from_source(F.col("source")))
    existing_keys = spark.table(SILVER_TRACE).select("uuid", "model_name")
    df = df_bronze_keyed.join(existing_keys, on=["uuid", "model_name"], how="left_anti")
    new_count = df.count()
    print(f"✅ Bronze has {bronze_count} rows, Silver already has {existing_keys.count()} rows")
    print(f"✅ Processing {new_count} NEW rows only")
else:
    df = df_bronze
    new_count = bronze_count
    print(f"✅ Silver table doesn't exist yet. Processing all {new_count} rows")

# COMMAND ----------

# Skip if no new rows to process
if new_count == 0:
    print("✅ No new rows — Silver is up to date")
else:
    # Multi-format parsing + match metrics live in src/traceops/silver.py (unit tested)
    df_transformed = transform_traces(df)
    df_good, df_bad = split_good_bad(df_transformed)

    print(f"✅ Good records: {df_good.count()}")
    print(f"⚠️ Quarantine records: {df_bad.count()}")

# COMMAND ----------

if new_count > 0:
    # Select final Silver columns
    silver_output = (
        df_good
        .select(*SILVER_COLUMNS)
        .withColumn("ingest_date", F.current_date())
    )

    if not silver_exists:
        (
            silver_output
            .write
            .mode("overwrite")
            .option("overwriteSchema", "true")
            .saveAsTable(SILVER_TRACE)
        )
        print(f"✅ Silver table created: {SILVER_TRACE}")
    else:
        silver_output.write.mode("append").saveAsTable(SILVER_TRACE)
        print(f"✅ Appended new rows to Silver")

    # Write quarantine if any bad records
    if df_bad.count() > 0:
        (
            df_bad
            .select(
                F.lit("toucan_raw").alias("source_table"),
                "uuid",
                "messages",
                F.lit("json_parse_failed").alias("dq_rule_failed"),
                "parse_status",
                F.current_timestamp().alias("quarantine_ts")
            )
            .write
            .mode("append")
            .option("overwriteSchema", "true")
            .saveAsTable(QUARANTINE)
        )
        print(f"✅ Quarantine records written: {QUARANTINE}")
    else:
        print("✅ No quarantine records")

# COMMAND ----------

# Verify final Silver state
result = spark.table(SILVER_TRACE)
total = result.count()
print(f"✅ Total Silver rows: {total}")

result.select(
    F.avg("tool_call_count").alias("avg_tool_calls"),
    F.avg("target_tool_count").alias("avg_target_tools"),
    F.round(F.avg("match_rate"), 4).alias("avg_match_rate"),
    F.avg("available_tool_count").alias("avg_available_tools")
).show()

# Breakdown by model
result.groupBy("model_name").agg(
    F.count("*").alias("traces"),
    F.round(F.avg("match_rate") * 100, 2).alias("avg_match_rate_pct"),
    F.round(F.avg("tool_call_count"), 2).alias("avg_tool_calls")
).orderBy("model_name").show()
