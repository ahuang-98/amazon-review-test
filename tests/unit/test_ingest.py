"""Offline checks of Athena planning, failure handling and downloads."""

import csv
import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from amazon_review_sentiment import ingest

CHECK = "product_category,n_reviews\nApparel,11\nBeauty,12\nElectronics,13\nSports,14\n"


def test_default_reads_only_the_selected_table():
    args = ingest.arguments(["--bucket", "my-test-bucket", "--modulus", "200"])
    table, steps = ingest.plan(args, "abc")
    assert table == "dsoaws.amazon_reviews_parquet"
    assert list(steps) == list(ingest.EXPORTS)
    for query in steps.values():
        assert "CREATE " not in query and table in query and "${" not in query
        assert all(f"'{cat}'" in query for cat in ingest.CATEGORIES)
    assert "xxhash64" in steps["05_sample"] and "200) = 0" in steps["05_sample"]


def test_rebuild_checks_raw_then_creates_separate_parquet_table():
    args = ingest.arguments(["--write-sql", "--raw-prefix", "s3://test-bucket/tsv"])
    table, steps = ingest.plan(args, "abc")
    assert table == "mle_v2_ah.reviews_abc"
    assert list(steps) == sorted(steps)
    assert "s3://test-bucket/tsv/" in steps["00b_register"]
    assert "mle_v2_ah.raw_abc" in steps["00b_verify"]
    assert "partitioned_by" in steps["00c_parquet"]
    assert table in steps["01_check"]


@pytest.mark.parametrize(
    "bad",
    [
        ["--table", "bad;drop"],
        ["--modulus", "0"],
        ["--raw-prefix", "s3://test-bucket/"],
        ["--raw-prefix", "s3://test-bucket/stat5293/"],
        ["--tsv-table", "unsafe.name'"],
    ],
)
def test_rejects_invalid_options_before_aws(bad):
    with pytest.raises(SystemExit):
        ingest.arguments(["--bucket", "test-bucket", *bad])


def test_zero_stops_before_expensive_queries_and_preserves_existing_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    previous = Path("data/check.csv")
    previous.parent.mkdir()
    previous.write_text("prior result", encoding="utf-8")
    session = Mock()
    monkeypatch.setattr(ingest.boto3, "Session", lambda **kwargs: session)
    executed = Mock(return_value={})
    monkeypatch.setattr(ingest, "execute", executed)
    monkeypatch.setattr(ingest, "download", lambda q, p, *_: p.write_text(CHECK.replace("12", "0")))
    with pytest.raises(ValueError, match="Beauty"):
        ingest.run(ingest.arguments(["--bucket", "test-bucket"]))
    assert executed.call_count == 1
    assert previous.read_text() == "prior result"
    assert not Path("data/athena.json").exists()


def test_uses_effective_workgroup_url_and_records_only_aggregates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    session, athena, s3 = Mock(), Mock(), Mock()
    monkeypatch.setattr(ingest.boto3, "Session", lambda **kwargs: session)
    session.client.side_effect = {"athena": athena, "s3": s3}.__getitem__
    athena.start_query_execution.return_value = {"QueryExecutionId": "queryid"}
    athena.get_query_execution.return_value = {
        "QueryExecution": {
            "Status": {"State": "SUCCEEDED"},
            "ResultConfiguration": {"OutputLocation": "s3://enforced/private/queryid.csv"},
            "Statistics": {"DataScannedInBytes": 812, "TotalExecutionTimeInMillis": 130},
        }
    }

    def download(bucket, key, path):
        assert (bucket, key) == ("enforced", "private/queryid.csv")
        path = Path(path)
        path.write_text(CHECK.replace("n_reviews", ingest.SIGNATURE[path.name]))

    s3.download_file.side_effect = download
    ingest.run(ingest.arguments(["--bucket", "my-bucket"]))
    receipt = Path("data/athena.json").read_text()
    assert all(word not in receipt for word in ("my-bucket", "enforced", "private", "queryid"))
    summary = json.loads(receipt)
    assert len(summary["queries"]) == 5
    assert summary["queries"][0]["bytes_scanned"] == 812
    assert (
        summary["sha256"]["reviews.csv"]
        == hashlib.sha256(CHECK.replace("n_reviews", "review_id").encode()).hexdigest()
    )


def test_managed_results_preserve_quoted_text_nulls_and_header(tmp_path):
    athena = Mock()
    header = {"Data": [{"VarCharValue": "review_body"}, {"VarCharValue": "review_date"}]}
    review = {"Data": [{"VarCharValue": 'nice, "good"\nand useful'}, {}]}
    athena.get_paginator.return_value.paginate.return_value = [
        {"ResultSet": {"Rows": [header]}},
        {"ResultSet": {"Rows": [review]}},
    ]
    output = tmp_path / "reviews.csv"
    ingest.download({"QueryExecutionId": "abc"}, output, athena, Mock())
    with output.open(newline="") as f:
        assert list(csv.reader(f)) == [["review_body", "review_date"], ['nice, "good"\nand useful', ""]]


def test_timeout_cancels_only_the_current_query():
    athena = Mock()
    athena.start_query_execution.return_value = {"QueryExecutionId": "timed-out"}
    athena.get_query_execution.return_value = {"QueryExecution": {"Status": {"State": "RUNNING"}}}
    with pytest.raises(TimeoutError):
        ingest.execute(athena, "SELECT 1", "primary", None, timeout=0)
    athena.stop_query_execution.assert_called_once_with(QueryExecutionId="timed-out")
