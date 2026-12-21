import csv
from pathlib import Path

import pytest

from amazon_review_sentiment import sample


def example(path: Path, *extra):
    rows = [[f"review{j}", "00019", "001", c, "3", "Good,", "not perfect.\nOk", ""]
            for j, c in enumerate(sample.CATEGORIES)]
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(sample.FIELDS)
        writer.writerows(rows + list(extra))
    return rows


def test_preserve_ids_and_collapse_exact_copies(tmp_path):
    p = tmp_path / "sample.csv"
    duplicate = example(p)[0]
    example(p, duplicate)
    df = sample.load_reviews(p)
    assert len(df) == 4 and df.attrs["removed"] == 1
    assert df.customer_id.unique().tolist() == ["00019"]
    assert df.split.nunique() == 1
    assert df.iloc[0].text == "Good, not perfect. Ok"


def test_conflicting_duplicates_rejected(tmp_path):
    p = tmp_path / "sample.csv"
    row = example(p)[0]
    row[4] = "5"
    example(p, row)
    with pytest.raises(ValueError, match="Conflicting"):
        sample.load_reviews(p)


def test_split_stable_and_trimmed():
    assert sample.customer_split("001 ") == sample.customer_split("001")
    assert set(map(sample.customer_split, map(str, range(500)))) == set(sample.SPLITS)
    with pytest.raises(ValueError, match="Blank"):
        sample.customer_split(" ")


def test_change_in_aggregate_rejected(tmp_path):
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "athena.json").write_text('{"sha256":{}}')
    (folder / "check.csv").write_text("changed")
    with pytest.raises(ValueError, match="check.csv"):
        sample.verify_exports(tmp_path)


def test_category_coverage_and_leakage(tmp_path):
    p = tmp_path / "sample.csv"
    example(p)
    df = sample.load_reviews(p)
    with pytest.raises(ValueError, match="absent"):
        sample.audit_split(df)
    df["split"] = ["train", "train", "test", "validation"]
    with pytest.raises(ValueError, match="leakage"):
        sample.audit_split(df)
