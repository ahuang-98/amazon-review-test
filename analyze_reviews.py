"""Count star ratings and measure review length by product category."""

import csv
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from typing import TextIO

SAMPLE = Path(__file__).with_name("sample_reviews.csv")
COLUMNS = {"product_category", "star_rating", "review_headline", "review_body"}


def parse_rating(value: str) -> int:
    """Keep the five possible star ratings as distinct labels."""
    if value.strip() not in {"1", "2", "3", "4", "5"}:
        raise ValueError("Expected a star rating from 1 to 5")
    return int(value)


def clean_text(headline: str, body: str) -> str:
    """Normalize whitespace while keeping negations and punctuation."""
    return " ".join((headline + " " + body).split())


def summarize(source: TextIO) -> dict:
    """Read the CSV once and count ratings and words within each category."""
    reader = csv.DictReader(source)
    missing = COLUMNS.difference(reader.fieldnames or [])
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))

    ratings = defaultdict(Counter)
    words = Counter()
    for row in reader:
        category = (row["product_category"] or "").strip()
        text = clean_text(row["review_headline"] or "", row["review_body"] or "")
        if not category or not text:
            raise ValueError(f"Line {reader.line_num}: missing category or review text")
        try:
            stars = parse_rating(row["star_rating"] or "")
        except ValueError as error:
            raise ValueError(f"Line {reader.line_num}: invalid star rating") from error
        ratings[category][stars] += 1
        words[category] += len(text.split())

    return {
        category: (counts, words[category] / sum(counts.values()))
        for category, counts in ratings.items()
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path, default=SAMPLE, help="Input CSV")
    args = parser.parse_args()
    try:
        with args.file.open(encoding="utf-8-sig", newline="") as source:
            groups = summarize(source)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))

    if not groups:
        parser.error("The CSV contains no reviews.")
    print(f"{'Category':<16} 1 star  2 stars  3 stars  4 stars  5 stars  Avg words")
    for category, (counts, average) in sorted(groups.items()):
        row = "".join(f"{counts[stars]:>8}" for stars in range(1, 6))
        print(f"{category:<15}{row}{average:>11.1f}")


if __name__ == "__main__":
    main()
