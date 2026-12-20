"""Check review data before training. Print aggregate counts as Markdown."""

import csv
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from typing import TextIO

from analyze_reviews import COLUMNS, SAMPLE, clean_text, parse_rating

CATEGORIES = ("Apparel", "Beauty", "Electronics", "Sports")
EXPORT_FIELDS = {"review_id", "customer_id", "review_date"}


def audit(source: TextIO, *, athena=False) -> dict:
    """Count every failed check but only reject a given row once."""
    reader = csv.DictReader(source, strict=True)
    fields = reader.fieldnames or []
    if len(fields) != len(set(fields)):
        raise ValueError("Duplicate column names")
    required = COLUMNS | EXPORT_FIELDS if athena else COLUMNS
    missing = required.difference(fields)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))

    counts = {name: Counter() for name in CATEGORIES}
    issues = Counter()
    seen_ids = set()
    total = 0
    for row in reader:
        total += 1
        if None in row or None in row.values():
            issues["Wrong number of fields"] += 1
            continue

        problems = []
        category = row["product_category"].strip()
        if category not in counts:
            problems.append("Missing or unexpected category")
        if not clean_text(row["review_headline"], row["review_body"]):
            problems.append("Empty headline and body")
        try:
            stars = parse_rating(row["star_rating"])
        except ValueError:
            problems.append("Invalid star rating")

        if athena:
            if not row["customer_id"].strip():
                problems.append("Missing customer ID")
            review_id = row["review_id"].strip()
            if not review_id:
                problems.append("Missing review ID")
            elif review_id in seen_ids:
                problems.append("Repeated review ID")
            else:
                seen_ids.add(review_id)

        if problems:
            issues.update(problems)
        else:
            counts[category][stars] += 1

    passed = sum(sum(group.values()) for group in counts.values())
    return {"total": total, "passed": passed, "issues": issues, "counts": counts}


def successful(result: dict) -> bool:
    """Require all four categories, but allow some rating levels to be absent."""
    return result["total"] == result["passed"] and all(result["counts"].values())


def report(result: dict, *, sample=False, athena=False) -> str:
    title = "Sample review checks" if sample else "Review data checks"
    lines = ["# " + title, ""]
    if sample:
        lines += [
            "The reviews in `sample_reviews.csv` are fictional. This checks the",
            "input format and rating counts before working with the Amazon data.",
            "",
            "Reproduce with `python3 audit_reviews.py` from the repository root.",
            "",
        ]
    total, passed = result["total"], result["passed"]
    status = "Passed" if successful(result) else "Needs review"
    lines += [
        f"**{status}** · {total} rows read · {passed} accepted · {total - passed} flagged",
        "",
        "## Accepted reviews by star rating",
        "",
        "| Category | 1 | 2 | 3 | 4 | 5 | Total |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for category, group in result["counts"].items():
        values = [str(group[star]) for star in range(1, 6)]
        lines.append(f"| {category} | " + " | ".join(values) + f" | {sum(group.values())} |")

    lines += ["", "## Checks", "",
              "- Each row needs a selected category, a 1–5 rating and some text in the headline or body.",
              "- Each category needs at least one accepted review. A missing star level is allowed."]
    if athena:
        lines += ["- Customer and review IDs must be present. Repeated review IDs are flagged after the first occurrence."]
    else:
        lines += ["- Use `python3 audit_reviews.py --athena data/reviews.csv` to check the export schema and IDs."]
    if result["issues"]:
        lines += ["", "## Flagged rows", "", "One row can fail multiple checks.", ""]
        lines += [f"- {reason} ({n})" for reason, n in sorted(result["issues"].items())]
    absent = [c for c, group in result["counts"].items() if not group]
    if absent:
        lines += ["", "No accepted reviews for " + ", ".join(absent) + "."]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="?", default=SAMPLE)
    parser.add_argument("--athena", action="store_true", help="Check the seven-column sample export and IDs")
    args = parser.parse_args()
    try:
        with args.file.open(encoding="utf-8-sig", newline="") as source:
            result = audit(source, athena=args.athena)
    except (OSError, csv.Error, ValueError) as exc:
        parser.error(str(exc))
    print(report(result, sample=args.file.resolve() == SAMPLE.resolve(), athena=args.athena), end="")
    return 0 if successful(result) else 1


if __name__ == "__main__":
    raise SystemExit(main())
