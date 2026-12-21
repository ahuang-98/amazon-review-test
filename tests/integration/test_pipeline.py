"""Exercise the pipeline with synthetic Athena exports in a temporary directory."""
import json
from pathlib import Path
import random

import joblib
import pandas as pd

from amazon_review_sentiment import eda, evaluate, sample, train


def write_inputs(root: Path) -> None:
    """Make the five CSVs from the same 800 fictional reviews. No AWS access."""
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    rng = random.Random(5293)
    subjects = {"Apparel": "sweater", "Beauty": "lotion",
                "Electronics": "speaker", "Sports": "racket"}
    opinions = ["Very disappointed", "Not good", "Just okay", "Quite good", "Love it"]
    rows = []
    for i in range(200):
        customer = f"cust_{i:05d}"
        for j, (category, item) in enumerate(subjects.items()):
            star = rng.choice([1, 2, 3, 4, 4, 5, 5, 5])
            # Occasional disagreement between rating and language creates real errors.
            headline = opinions[(star - 1 + int(i % 6 == j)) % 5]
            if sample.customer_split(customer) != "train":
                headline += " heldoutonly"
            extra = rng.choice([0, 2, 6, 12])
            body = f"I bought this {item}, then tried it out.\n"
            body += "The color was exactly what I saw in the listing. " * extra
            rows.append([f"review_{i}_{j}", customer, f"item_{j}_{i % 17}",
                         category, star, headline, body.strip(), f"201{i % 6}-05-01"])

    reviews = pd.DataFrame(rows, columns=sample.FIELDS)
    reviews.to_csv(data / "reviews.csv", index=False)
    reviews["year"] = reviews.review_date.str[:4].astype(int)
    reviews["length"] = reviews.review_body.str.split().str.len()
    reviews["five"] = reviews.star_rating.eq(5)
    cat = "product_category"
    counts = reviews.groupby(cat).agg(
        n_reviews=("review_id", "size"), unique_review_ids=("review_id", "nunique"),
        unique_products=("product_id", "nunique"), unique_customers=("customer_id", "nunique"))
    counts[["n_reviews"]].to_csv(data / "check.csv")
    counts["nonblank_review_ids"] = counts["eligible_reviews"] = counts.n_reviews
    counts["approx_customers"] = counts.unique_customers
    counts["approx_products"] = counts.unique_products
    counts[["duplicate_review_rows", "missing_review_ids", "missing_product_ids",
            "missing_customer_ids", "missing_dates", "invalid_ratings", "missing_headlines",
            "missing_bodies", "missing_text"]] = 0
    counts.to_csv(data / "counts.csv")
    rating = reviews.groupby([cat, "star_rating"]).length.agg(
        n_reviews="size", mean_body_words="mean", median_body_words="median",
        p90_body_words=lambda x: x.quantile(.9))
    rating[["missing_headlines", "missing_bodies", "missing_text"]] = 0
    rating.to_csv(data / "eda.csv")
    annual = reviews.groupby([cat, "year"]).agg(
        n_reviews=("review_id", "size"), valid_ratings=("star_rating", "count"),
        mean_rating=("star_rating", "mean"), five_star_reviews=("five", "sum"))
    annual.rename_axis(index=[cat, "review_year"]).to_csv(data / "yearly.csv")
    meta = {"created_utc": "2026-01-01T00:00:00+00:00", "database": "fixture",
            "table": "synthetic", "source_type": "existing_parquet", "region": "us-east-1",
            "mode": "fixture", "modulus": 1, "queries": [],
            "sha256": {name: sample.checksum(data / name) for name in sample.EXPORTS}}
    (data / "athena.json").write_text(json.dumps(meta))


def test_exports_to_held_out_metrics(tmp_path):
    write_inputs(tmp_path)
    eda.run(tmp_path)
    sample.run(tmp_path)
    prepared = pd.read_csv(tmp_path / "data/prepared.csv")
    assert len(prepared) == 800
    assert prepared.groupby("customer_id").split.nunique().eq(1).all()
    assert prepared.groupby("customer_id").product_category.nunique().eq(4).all()

    tables = tmp_path / "reports/tables"
    winner = train.run(tmp_path)
    validation = pd.read_csv(tables / "validation.csv")
    assert winner == validation.loc[validation.macro_f1.idxmax(), "model"]
    bundle = joblib.load(tmp_path / "models/review_models.joblib")
    assert "heldoutonly" not in bundle["vectorizer"].vocabulary_
    assert not (tables / "test_overall.csv").exists()

    evaluate.run(tmp_path)
    result = pd.read_csv(tables / "test_overall.csv")
    assert set(result.model) == {"Dummy", "Naive Bayes", "Logistic regression", "LightGBM"}
    n_test = prepared.split.eq("test").sum()
    assert result.n.eq(n_test).all()
    assert result.macro_f1.between(0, 1).all()
    for name, column in [("test_by_category", "n"), ("test_by_length", "n"),
                         ("test_by_star", "support"), ("confusion", "n")]:
        groups = pd.read_csv(tables / f"{name}.csv")
        assert set(groups.model) == set(result.model)
        assert groups.groupby("model")[column].sum().eq(n_test).all()
    for path in tables.iterdir():
        if path.suffix in {".csv", ".json"}:
            content = path.read_text()
            for private in ("cust_000", "item_0_", "review_0_", "heldoutonly", "I bought this"):
                assert private not in content

    from pypdf import PdfReader
    import pytest
    from amazon_review_sentiment import publish, report
    publish.verify_metrics(tables)
    # Test the renderer privately. Publishing refuses simulated runs.
    with pytest.raises(ValueError, match="fixtures"):
        publish.preflight(tmp_path)
    internal = tmp_path / "test.pdf"
    meta = sample.verify_exports(tmp_path)
    report.write(tmp_path, meta, {"passed": 1, "failed": 0, "skipped": 0}, internal)
    pdf = PdfReader(internal)
    assert len(pdf.pages) == 10
    text = "\n".join(page.extract_text() for page in pdf.pages)
    assert "SYNTHETIC TEST DATA" in text and winner in text and "Parquet conversion" in text
    assert not any(s in text for s in ("heldoutonly", "cust_000", "I bought this"))
    with pytest.raises(RuntimeError, match="complete"):
        evaluate.run(tmp_path)
