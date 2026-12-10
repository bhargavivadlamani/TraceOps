"""Silver-layer transforms for Toucan agent traces.

Pure DataFrame -> DataFrame functions (no table I/O), so they can be unit
tested with a local SparkSession and reused by notebooks/04_silver_toucan.py.
"""

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, StringType, StructField, StructType

# Covers both message formats:
#   SFT:          role="tool_call", tool name inside `content`
#   Kimi-K2/Qwen: role="assistant" with a `function_call` struct
MESSAGE_SCHEMA = ArrayType(
    StructType(
        [
            StructField("role", StringType()),
            StructField("content", StringType()),
            StructField(
                "function_call",
                StructType(
                    [
                        StructField("name", StringType()),
                        StructField("arguments", StringType()),
                    ]
                ),
            ),
            StructField("name", StringType()),
        ]
    )
)

TOOLS_SCHEMA = ArrayType(
    StructType(
        [
            StructField("type", StringType()),
            StructField(
                "function",
                StructType(
                    [
                        StructField("name", StringType()),
                        StructField("description", StringType()),
                    ]
                ),
            ),
        ]
    )
)

SFT_TOOL_NAME_PATTERN = r"'name':\s*'([^']+)'"

SILVER_COLUMNS = [
    "uuid",
    "subset_name",
    "model_name",
    "question",
    "total_messages",
    "tool_call_count",
    "tool_response_count",
    "tools_used",
    "target_tools",
    "target_tool_count",
    "available_tool_count",
    "target_tools_matched",
    "match_rate",
    "parse_status",
]


def model_name_from_source(source: Column) -> Column:
    """Map the bronze `source` label (e.g. toucan_kimi_0003) to a model name."""
    return (
        F.when(source.like("%kimi%"), "Kimi-K2")
        .when(source.like("%qwen%"), "Qwen3")
        .otherwise("SFT")
    )


def transform_traces(df: DataFrame) -> DataFrame:
    """Parse raw bronze traces and compute tool-selection match metrics."""
    return (
        df.withColumn("messages_array", F.from_json("messages", MESSAGE_SCHEMA))
        .withColumn(
            "parse_status",
            F.when(F.col("messages_array").isNull(), "FAILED").otherwise("OK"),
        )
        .withColumn("model_name", model_name_from_source(F.col("source")))
        .withColumn("total_messages", F.size("messages_array"))
        # Tool calls: SFT uses role "tool_call"; Kimi/Qwen use function_call
        .withColumn(
            "sft_tool_calls",
            F.size(F.filter("messages_array", lambda x: x["role"] == "tool_call")),
        )
        .withColumn(
            "fc_tool_calls",
            F.size(
                F.filter(
                    "messages_array", lambda x: x["function_call"]["name"].isNotNull()
                )
            ),
        )
        .withColumn("tool_call_count", F.greatest("sft_tool_calls", "fc_tool_calls"))
        # Tool responses: SFT uses "tool_response"; Kimi/Qwen use "function"
        .withColumn(
            "sft_responses",
            F.size(F.filter("messages_array", lambda x: x["role"] == "tool_response")),
        )
        .withColumn(
            "fc_responses",
            F.size(F.filter("messages_array", lambda x: x["role"] == "function")),
        )
        .withColumn(
            "tool_response_count", F.greatest("sft_responses", "fc_responses")
        )
        # Tool names used, from whichever format is present
        .withColumn(
            "sft_tools_array",
            F.transform(
                F.filter("messages_array", lambda x: x["role"] == "tool_call"),
                lambda x: F.regexp_extract(x["content"], SFT_TOOL_NAME_PATTERN, 1),
            ),
        )
        .withColumn(
            "fc_tools_array",
            F.transform(
                F.filter(
                    "messages_array", lambda x: x["function_call"]["name"].isNotNull()
                ),
                lambda x: x["function_call"]["name"],
            ),
        )
        .withColumn(
            "tools_used_array",
            F.when(F.size("fc_tools_array") > 0, F.col("fc_tools_array")).otherwise(
                F.col("sft_tools_array")
            ),
        )
        .withColumn("tools_used", F.array_join("tools_used_array", ", "))
        # Target and available tools
        .withColumn("target_tools_array", F.split(F.trim("target_tools"), r",\s*"))
        .withColumn("target_tool_count", F.size("target_tools_array"))
        .withColumn("tools_json", F.from_json("tools", TOOLS_SCHEMA))
        .withColumn(
            "available_tool_count",
            F.when(F.col("tools_json").isNull(), 0).otherwise(F.size("tools_json")),
        )
        # endswith() bridges the MCP server prefix: "lyrical-mcp-find_rhymes"
        # counts as a match for target "find_rhymes"
        .withColumn(
            "target_tools_matched",
            F.size(
                F.filter(
                    "target_tools_array",
                    lambda target: F.exists(
                        "tools_used_array", lambda used: used.endswith(target)
                    ),
                )
            ),
        )
        .withColumn(
            "match_rate",
            F.when(F.col("target_tool_count") == 0, F.lit(None)).otherwise(
                F.col("target_tools_matched") / F.col("target_tool_count")
            ),
        )
    )


def split_good_bad(df_transformed: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Split parsed traces into (good, quarantine) by parse_status."""
    return (
        df_transformed.filter(F.col("parse_status") == "OK"),
        df_transformed.filter(F.col("parse_status") == "FAILED"),
    )
