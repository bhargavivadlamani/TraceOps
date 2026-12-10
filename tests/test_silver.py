import json

import pytest
from pyspark.sql import SparkSession

from traceops.silver import SILVER_COLUMNS, split_good_bad, transform_traces

BRONZE_COLUMNS = ["uuid", "subset_name", "question", "target_tools", "tools", "messages", "source"]


@pytest.fixture(scope="session")
def spark():
    session = (
        SparkSession.builder.master("local[1]")
        .appName("traceops-tests")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


def tools_json(*names):
    return json.dumps([{"type": "function", "function": {"name": n, "description": ""}} for n in names])


def sft_messages(*tool_names):
    msgs = [{"role": "user", "content": "question"}]
    for name in tool_names:
        msgs.append({"role": "tool_call", "content": f"{{'name': '{name}', 'arguments': {{}}}}"})
        msgs.append({"role": "tool_response", "content": "ok"})
    msgs.append({"role": "assistant", "content": "answer"})
    return json.dumps(msgs)


def function_call_messages(*tool_names):
    msgs = [{"role": "user", "content": "question"}]
    for name in tool_names:
        msgs.append({"role": "assistant", "content": "", "function_call": {"name": name, "arguments": "{}"}})
        msgs.append({"role": "function", "name": name, "content": "ok"})
    msgs.append({"role": "assistant", "content": "answer"})
    return json.dumps(msgs)


def run(spark, rows):
    df = spark.createDataFrame(rows, BRONZE_COLUMNS)
    return {r["uuid"]: r for r in transform_traces(df).collect()}


def test_model_name_derived_from_source(spark):
    rows = [
        ("a", "SFT", "q", "x", tools_json("x"), sft_messages(), "toucan_sft_0001"),
        ("b", "Kimi-K2", "q", "x", tools_json("x"), sft_messages(), "toucan_kimi_0003"),
        ("c", "Qwen3", "q", "x", tools_json("x"), sft_messages(), "toucan_qwen_0010"),
    ]
    out = run(spark, rows)
    assert [out[k]["model_name"] for k in "abc"] == ["SFT", "Kimi-K2", "Qwen3"]


def test_sft_format_matches_with_mcp_prefix(spark):
    rows = [(
        "a", "SFT", "q", "find_rhymes",
        tools_json("lyrical-mcp-find_rhymes"),
        sft_messages("lyrical-mcp-find_rhymes"),
        "toucan_sft_0001",
    )]
    r = run(spark, rows)["a"]
    assert r["parse_status"] == "OK"
    assert r["tools_used"] == "lyrical-mcp-find_rhymes"
    assert r["tool_call_count"] == 1
    assert r["tool_response_count"] == 1
    assert r["target_tools_matched"] == 1
    assert r["match_rate"] == 1.0


def test_function_call_format_is_parsed(spark):
    rows = [(
        "a", "Kimi-K2", "q", "get_forecast, get_alerts",
        tools_json("weather-get_forecast", "weather-get_alerts", "dict-define"),
        function_call_messages("weather-get_forecast", "dict-define"),
        "toucan_kimi_0001",
    )]
    r = run(spark, rows)["a"]
    assert r["tools_used"] == "weather-get_forecast, dict-define"
    assert r["tool_call_count"] == 2
    assert r["tool_response_count"] == 2
    assert r["available_tool_count"] == 3
    assert r["target_tool_count"] == 2
    assert r["target_tools_matched"] == 1
    assert r["match_rate"] == 0.5


def test_no_tool_calls_gives_zero_match(spark):
    rows = [("a", "SFT", "q", "find_rhymes", tools_json("find_rhymes"), sft_messages(), "toucan_sft_0001")]
    r = run(spark, rows)["a"]
    assert r["tool_call_count"] == 0
    assert r["match_rate"] == 0.0


def test_unparseable_messages_are_quarantined(spark):
    rows = [
        ("good", "SFT", "q", "x", tools_json("x"), sft_messages("x"), "toucan_sft_0001"),
        ("bad", "SFT", "q", "x", None, "not json", "toucan_sft_0001"),
    ]
    df = spark.createDataFrame(rows, BRONZE_COLUMNS)
    good, bad = split_good_bad(transform_traces(df))
    assert [r["uuid"] for r in good.collect()] == ["good"]
    bad_rows = bad.collect()
    assert [r["uuid"] for r in bad_rows] == ["bad"]
    assert bad_rows[0]["available_tool_count"] == 0


def test_output_has_all_silver_columns(spark):
    rows = [("a", "SFT", "q", "x", tools_json("x"), sft_messages("x"), "toucan_sft_0001")]
    df = spark.createDataFrame(rows, BRONZE_COLUMNS)
    out = transform_traces(df).select(*SILVER_COLUMNS)
    assert out.columns == SILVER_COLUMNS
