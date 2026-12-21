"""Run the project's Athena SQL from the repository root with a Learner Lab role."""

import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from string import Template
from urllib.parse import urlsplit

import boto3
from botocore.exceptions import BotoCoreError, ClientError

SQL = Path(__file__).resolve().parents[2] / "sql"
CATEGORIES = {"Apparel", "Beauty", "Electronics", "Sports"}
EXPORTS = {
    "01_check": "check.csv",
    "02_counts": "counts.csv",
    "03_eda": "eda.csv",
    "04_yearly": "yearly.csv",
    "05_sample": "reviews.csv",
}
# Catch common manual errors (e.g. saving the same SELECT under five names).
# The EDA and sampling modules enforce the complete schema and cross-check totals.
SIGNATURE = {
    "check.csv": "n_reviews",
    "counts.csv": "eligible_reviews",
    "eda.csv": "median_body_words",
    "yearly.csv": "review_year",
    "reviews.csv": "review_id",
}
IDENTIFIER = r"[a-zA-Z][a-zA-Z0-9_]*"
BUCKET = r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]"


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bucket", help="Private lab results bucket name, without s3://")
    p.add_argument(
        "--region", default=os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "us-east-1"
    )
    p.add_argument("--workgroup", default="primary")
    p.add_argument("--managed", action="store_true", help="Use a workgroup with Athena managed results")
    p.add_argument("--database", default="dsoaws")
    p.add_argument("--table", default="amazon_reviews_parquet")
    p.add_argument("--modulus", type=int, default=100, help="Sample about 1/N of eligible review IDs")
    build = p.add_mutually_exclusive_group()
    build.add_argument("--raw-prefix", help="Build fresh Parquet from s3://bucket/four-tsv-files/")
    build.add_argument("--tsv-table", help="Build fresh Parquet from an existing database.tsv_table")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Run only the four-category count check")
    mode.add_argument(
        "--write-sql", action="store_true", help="Prepare SQL in data/sql/ without AWS calls"
    )
    mode.add_argument(
        "--from-csv", action="store_true", help="Record a manual download in data/ offline"
    )
    a = p.parse_args(argv)
    if not a.bucket and not (a.managed or a.write_sql or a.from_csv):
        p.error("Supply --bucket NAME or use --managed for Athena managed results.")
    if a.bucket and not re.fullmatch(BUCKET, a.bucket):
        p.error("--bucket takes the bucket name alone, without s3:// or a folder.")
    if not all(re.fullmatch(IDENTIFIER, v) for v in (a.database, a.table)):
        p.error("Use a simple database and table name with letters, numbers and underscores.")
    if not 1 <= a.modulus <= 1_000_000:
        p.error("--modulus must be between 1 and 1000000.")
    if a.tsv_table and not re.fullmatch(rf"{IDENTIFIER}\.{IDENTIFIER}", a.tsv_table):
        p.error("--tsv-table must be of the form database.table.")
    if a.raw_prefix:
        if not re.fullmatch(rf"s3://{BUCKET}/[a-zA-Z0-9_.=-]+(?:/[a-zA-Z0-9_.=-]+)*/?", a.raw_prefix):
            p.error("Use a dedicated --raw-prefix such as s3://my-lab-bucket/reviews/raw/.")
        a.raw_prefix = a.raw_prefix.rstrip("/") + "/"
        if f"s3://{a.bucket}/stat5293/results/".startswith(a.raw_prefix):
            p.error("Keep the raw directory separate from stat5293/results/.")
    if (a.raw_prefix or a.tsv_table) and (a.check_only or a.from_csv or a.managed):
        p.error("Use --database and --table with this mode. Rebuilding requires S3 results.")
    return a


def render(name, **values):
    return Template((SQL / f"{name}.sql").read_text(encoding="utf-8")).substitute(values).strip()


def plan(args, run_id):
    """Return one SQL statement per step. Only explicit build options create resources."""
    steps = {}
    table = f"{args.database}.{args.table}"
    if args.raw_prefix or args.tsv_table:
        table = f"mle_v2_ah.reviews_{run_id}"
        raw = args.tsv_table or f"mle_v2_ah.raw_{run_id}"
        steps["00a_database"] = render("00a_database")
        if args.raw_prefix:
            steps["00b_register"] = render("00b_register", raw_table=raw, raw_prefix=args.raw_prefix)
        steps["00b_verify"] = render("01_check", table=raw)
        steps["00c_parquet"] = render("00c_parquet", table=table, raw_table=raw)
    for name in EXPORTS:
        steps[name] = render(name, table=table, modulus=args.modulus)
        if args.check_only:
            break
    return table, steps


def check_categories(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    counts = {row["product_category"]: int(row["n_reviews"]) for row in rows}
    if len(rows) != 4 or set(counts) != CATEGORIES or min(counts.values()) <= 0:
        missing = sorted(cat for cat in CATEGORIES if counts.get(cat, 0) <= 0)
        raise ValueError(
            f"Expected four positive category counts. Missing or zero: {missing}. "
            "Check the region, table and partitions. See docs/athena.md for rebuilding."
        )
    print("  " + ", ".join(f"{k} {v:,}" for k, v in sorted(counts.items())))
    return counts


def execute(athena, statement, workgroup, output, timeout=1800):
    request = {"QueryString": statement, "WorkGroup": workgroup}
    if output:
        request["ResultConfiguration"] = {"OutputLocation": output}
    qid = athena.start_query_execution(**request)["QueryExecutionId"]
    deadline = time.monotonic() + timeout
    try:
        while True:
            query = athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]
            status = query["Status"]
            if status["State"] == "SUCCEEDED":
                return query
            if status["State"] in {"FAILED", "CANCELLED"}:
                raise RuntimeError(status.get("StateChangeReason") or status["State"])
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Athena exceeded {timeout} seconds. Inspect query history.")
            time.sleep(2)
    except (KeyboardInterrupt, TimeoutError):
        athena.stop_query_execution(QueryExecutionId=qid)
        raise


def download(query, path, athena, s3):
    # Workgroup settings can override the requested output location.
    location = query.get("ResultConfiguration", {}).get("OutputLocation")
    if location:
        url = urlsplit(location)
        if url.scheme != "s3" or not url.path.endswith(".csv"):
            raise ValueError("Athena did not return a SELECT CSV. Check the results settings.")
        s3.download_file(url.netloc, url.path.lstrip("/"), str(path))
        return
    # Athena managed results have no customer S3 URI. The first page includes the header.
    pages = athena.get_paginator("get_query_results").paginate(
        QueryExecutionId=query["QueryExecutionId"]
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        for page in pages:
            for row in page["ResultSet"]["Rows"]:
                writer.writerow([cell.get("VarCharValue", "") for cell in row["Data"]])


def fetch(args, steps, output, directory):
    session = boto3.Session(region_name=args.region)
    athena, s3 = session.client("athena"), session.client("s3")
    stats = []
    raw_counts = None
    for name, statement in steps.items():
        print(f"Running {name} ...", flush=True)
        query = execute(athena, statement, args.workgroup, output)
        details = query.get("Statistics", {})
        scanned = details.get("DataScannedInBytes", 0)
        elapsed = details.get("TotalExecutionTimeInMillis", 0)
        stats.append({"name": name, "bytes_scanned": scanned, "elapsed_ms": elapsed})
        print(f"  {scanned / 10**6:,.1f} MB scanned, {elapsed / 1000:.1f} s")
        if name in EXPORTS or name == "00b_verify":
            path = directory / EXPORTS.get(name, "raw_check.csv")
            download(query, path, athena, s3)
            if name == "00b_verify":
                raw_counts = check_categories(path)
            elif name == "01_check":
                counts = check_categories(path)
                if raw_counts is not None and raw_counts != counts:
                    raise ValueError(
                        "Raw and Parquet counts differ. Check that source files did not change."
                    )
    return stats


def manifest(args, table, directory, stats):
    csv.field_size_limit(32 * 1024 * 1024)
    hashes = {}
    for filename in EXPORTS.values():
        path = directory / filename
        with path.open("rb") as stream:
            hashes[filename] = hashlib.file_digest(stream, "sha256").hexdigest()
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader, [])
            if not {"product_category", SIGNATURE[filename]}.issubset(header) or not next(reader, []):
                raise ValueError(f"{filename} is empty or has an incorrect header. Check your export.")
    db, name = table.split(".")
    return {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "database": db,
        "table": name,
        "region": args.region,
        "modulus": args.modulus,
        "source_type": "rebuilt_parquet" if args.raw_prefix or args.tsv_table else "existing_parquet",
        "mode": "manual" if args.from_csv else "boto3",
        "queries": stats,
        "sha256": hashes,
    }


def run(args):
    data = Path("data")
    data.mkdir(exist_ok=True)
    run_id = uuid.uuid4().hex[:12]
    table, steps = plan(args, run_id)
    print(f"Parquet table: {table} ({args.region})")
    if args.write_sql:
        folder = data / "sql" / run_id
        folder.mkdir(parents=True)
        for name, statement in steps.items():
            (folder / f"{name}.sql").write_text(statement + ";\n", encoding="utf-8")
        print(f"Run the SQL files in {folder} in order. See docs/athena.md for filenames.")
        return
    # Keep existing data intact through query execution, download and validation.
    with tempfile.TemporaryDirectory(dir=data) as temp:
        stage = Path(temp)
        if args.from_csv:
            check_categories(data / "check.csv")
            record = manifest(args, table, data, [])
        else:
            output = None if args.managed else f"s3://{args.bucket}/stat5293/results/{run_id}/"
            stats = fetch(args, steps, output, stage)
            if args.check_only:
                return
            record = manifest(args, table, stage, stats)
            for name in EXPORTS.values():
                (stage / name).replace(data / name)
        receipt = stage / "athena.json"
        receipt.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        receipt.replace(data / receipt.name)
    print("Five CSVs and data/athena.json ready. Keep data/ private.")


def main():
    try:
        run(arguments())
    except (BotoCoreError, ClientError, OSError, RuntimeError, ValueError, KeyError, csv.Error) as error:
        raise SystemExit(
            f"Export stopped: {error}\nCheck the active lab role, region, table, "
            "results bucket and workgroup. See docs/athena.md."
        ) from error


if __name__ == "__main__":
    main()
