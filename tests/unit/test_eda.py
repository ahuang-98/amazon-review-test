"""Small independent full-data exports, including one invalid and one missing date."""

import pandas as pd
import pytest

from amazon_review_sentiment import eda


@pytest.fixture
def exports(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    rows = {
        "check": (["n_reviews"], [(5,)]),
        "counts": (["n_reviews", *eda.COUNTS], [
            (5, 5, 4, 1, 4, 3, 3, 4, 1, 1, 1, 0, 0, 0, 1, 1, 4)
        ]),
        "eda": (["star_rating", "n_reviews", *eda.TEXT, *eda.LENGTH], [
            (0, 1, 1, 1, 1, None, None, None),
            (1, 1, 0, 0, 0, 10, 10, 10),
            (5, 3, 0, 0, 0, 6, 5, 9),
        ]),
        "yearly": (["review_year", "n_reviews", "valid_ratings", "mean_rating", "five_star_reviews"], [
            (0, 1, 0, None, 0),
            (2014, 4, 4, 4, 3),
        ]),
    }
    for name, (fields, values) in rows.items():
        records = [(cat, *row) for cat in eda.COLORS for row in values]
        pd.DataFrame(records, columns=[eda.CATEGORY, *fields]).to_csv(data / f"{name}.csv", index=False)
    return data


def test_denominators_and_plots(exports):
    eda.run(exports.parent)
    report = exports.parent / "reports"
    counts = pd.read_csv(report / "tables/counts.csv")
    assert (counts.mean_body_words == 7).all()  # Weighted by number of nonblank bodies.
    assert (counts.five_star_share == .75).all()  # Excludes invalid ratings.
    assert (counts.customer_relative_error == -.25).all()
    missing = pd.read_csv(report / "tables/missingness.csv")
    assert (missing[missing.field == "missing_text"].share == .2).all()  # Includes all rows.
    for plot in ["rating_and_length.png", "yearly.png"]:
        assert (report / "figures" / plot).read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize(("name", "field", "value", "error"), [
    ("check", "n_reviews", 6, "Category sizes"),
    ("counts", "duplicate_review_rows", 0, "Duplicate review"),
    ("counts", "eligible_reviews", 5, "Eligibility"),
    ("yearly", "five_star_reviews", 2, "Annual five-star"),
    ("eda", "missing_bodies", -1, "Invalid missing_bodies"),
])
def test_inconsistent_exports(exports, name, field, value, error):
    path = exports / f"{name}.csv"
    df = pd.read_csv(path)
    df.loc[df.index[-1], field] = value
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match=error):
        eda.summarize(exports)


def test_missing_category(exports):
    path = exports / "yearly.csv"
    yearly = pd.read_csv(path)
    yearly[yearly.product_category != "Beauty"].to_csv(path, index=False)
    with pytest.raises(ValueError, match="four categories"):
        eda.summarize(exports)
