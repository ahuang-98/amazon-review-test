"""Preserve string IDs, reject conflicting records and keep customers together."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pandas as pd

from analyze_reviews import clean_text, parse_rating
from audit_reviews import CATEGORIES

SPLITS = ("train", "validation", "test")
FIELDS = ("review_id", "customer_id", "product_id", "product_category", "star_rating",
          "review_headline", "review_body", "review_date")
EXPORTS = ("check.csv", "counts.csv", "eda.csv", "yearly.csv", "reviews.csv")


def checksum(path: Path) -> str:
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def verify_exports(root: Path) -> dict:
    """Catch mixed exports and accidental Excel edits before fitting or reporting."""
    data = root / "data"
    if not (data / "athena.json").exists():
        raise ValueError("No export manifest. Run the Athena step first (see docs/athena.md).")
    meta = json.loads((data / "athena.json").read_text())
    for name in EXPORTS:
        if not (data / name).is_file() or checksum(data / name) != meta["sha256"].get(name):
            raise ValueError(f"Missing or changed {name}. Restore the original Athena exports.")
    return meta


def customer_split(customer_id: str) -> str:
    key = customer_id.strip()
    if not key:
        raise ValueError("Blank customer ID")
    bucket = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big") % 100
    return "train" if bucket < 80 else ("validation" if bucket < 90 else "test")


def load_reviews(source: Path) -> pd.DataFrame:
    """Read only the sampled CSV. Preserve e.g. leading zeros, 'NA' and quoted line breaks."""
    csv.field_size_limit(32 * 1024 * 1024)
    with source.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src, strict=True)
        headers = reader.fieldnames or []
        if set(headers) != set(FIELDS) or len(headers) != len(FIELDS):
            raise ValueError("Expected the eight columns from the sampling query, each once.")
        rows = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Malformed CSV at line {reader.line_num}")
            rows.append(tuple(row[k] for k in FIELDS))
    df = pd.DataFrame.from_records(rows, columns=FIELDS)
    del rows
    if df.empty:
        raise ValueError("Empty sampling query result")
    n = len(df)
    for field in FIELDS[:5]:
        df[field] = df[field].str.strip()
    if set(df.product_category) != set(CATEGORIES):
        raise ValueError("Expected all four approved categories and no others")
    if df.review_id.eq("").any() or df.customer_id.eq("").any():
        raise ValueError("Blank customer or review ID")
    df = df.drop_duplicates().copy()
    if df.review_id.duplicated().any():
        raise ValueError("Conflicting rows for the same review ID. Inspect the source table.")
    df["star_rating"] = df.star_rating.map(parse_rating)
    df["text"] = [clean_text(a, b) for a, b in zip(df.pop("review_headline"), df.pop("review_body"))]
    if df.text.eq("").any():
        raise ValueError("A review is empty after whitespace normalization")
    df["words"] = df.text.map(lambda s: len(s.split()))
    df["split"] = df.customer_id.map(customer_split)
    df = df.sort_values("review_id").reset_index(drop=True)
    df.attrs["removed"] = n - len(df)
    return df


def audit_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if df.groupby("customer_id").split.nunique().max() != 1 or df.review_id.duplicated().any():
        raise ValueError("Customer leakage or repeated review IDs")
    counts = pd.crosstab(df.product_category, df.split).reindex(
        index=CATEGORIES, columns=SPLITS, fill_value=0)
    if counts.eq(0).any().any():
        raise ValueError("A category is absent in a split. Increase the sample before training.")
    if set(df.loc[df.split.eq("train"), "star_rating"]) != set(range(1, 6)):
        raise ValueError("Training needs examples of all five stars. Increase sample size.")
    support = pd.crosstab([df.product_category, df.split], df.star_rating).reindex(
        columns=range(1, 6), fill_value=0)
    train_products = set(df.loc[df.split.eq("train"), "product_id"]) - {""}
    test = df.loc[df.split.eq("test")]
    demo = df.loc[df.split.eq("train")].iloc[0]
    summary = {
        "exported": len(df) + df.attrs["removed"], "duplicates_removed": df.attrs["removed"],
        "retained": len(df), "overlapping_customers": 0,
        "customers": {s: int(df.loc[df.split.eq(s), "customer_id"].nunique()) for s in SPLITS},
        "test_known_product": int(test.product_id.isin(train_products).sum()),
        "test_with_product": int(test.product_id.ne("").sum()),
        "example": {"category": demo.product_category, "stars": int(demo.star_rating),
                    "words": int(demo.words), "split": "train"},
    }
    return counts, support, summary


def run(root: Path) -> None:
    manifest = verify_exports(root)
    data = root / "data"
    df = load_reviews(data / "reviews.csv")
    counts, support, summary = audit_split(df)
    eligible = pd.read_csv(data / "counts.csv").set_index("product_category").eligible_reviews
    if (counts.sum(axis=1) > eligible.reindex(counts.index)).any():
        raise ValueError("Sample larger than eligible population. Check source exports.")
    tables = root / "reports/tables"
    tables.mkdir(parents=True, exist_ok=True)
    counts.to_csv(tables / "split_counts.csv")
    support.to_csv(tables / "split_support.csv")
    df.to_csv(data / "prepared.csv", index=False)
    summary.update(prepared_sha256=checksum(data / "prepared.csv"),
                   reviews_sha256=manifest["sha256"]["reviews.csv"])
    (tables / "sample.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(counts.to_string(), flush=True)
    print(f"Kept {len(df):,} rows. Removed {df.attrs['removed']:,} copies. No customer overlap.")
    if support.eq(0).any().any():
        print("Some rating levels are absent within a group. Inspect split_support.csv.")


if __name__ == "__main__":
    run(Path.cwd())
