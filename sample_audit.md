# Sample review checks

The reviews in `sample_reviews.csv` are fictional. This checks the
input format and rating counts before working with the Amazon data.

Reproduce with `python3 audit_reviews.py` from the repository root.

**Passed** · 20 rows read · 20 accepted · 0 flagged

## Accepted reviews by star rating

| Category | 1 | 2 | 3 | 4 | 5 | Total |
|---|---:|---:|---:|---:|---:|---:|
| Apparel | 0 | 2 | 1 | 1 | 1 | 5 |
| Beauty | 0 | 0 | 1 | 2 | 2 | 5 |
| Electronics | 1 | 1 | 1 | 1 | 1 | 5 |
| Sports | 1 | 0 | 1 | 1 | 2 | 5 |

## Checks

- Each row needs a selected category, a 1–5 rating and some text in the headline or body.
- Each category needs at least one accepted review. A missing star level is allowed.
- Use `python3 audit_reviews.py --athena data/reviews.csv` to check the export schema and IDs.
