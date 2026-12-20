"""Tests for the sample CSV and the later Athena export."""

import unittest
from io import StringIO
from pathlib import Path

from analyze_reviews import SAMPLE
from audit_reviews import audit, report, successful

HEADER = "product_category,star_rating,review_headline,review_body\n"
EXPORT = "review_id,customer_id,product_category,star_rating,review_headline,review_body,review_date\n"


class AuditTests(unittest.TestCase):
    def test_sample_report_matches_file(self):
        with SAMPLE.open(encoding="utf-8-sig", newline="") as source:
            result = audit(source)
        self.assertTrue(successful(result))
        self.assertEqual(result["passed"], 20)
        self.assertEqual(result["counts"]["Apparel"][2], 2)
        saved = Path(__file__).with_name("sample_audit.md")
        self.assertEqual(report(result, sample=True), saved.read_text(encoding="utf-8"))

    def test_one_row_with_several_problems(self):
        result = audit(StringIO(HEADER + "Other,0, , \nBeauty,4,Good,\n"))
        self.assertEqual((result["total"], result["passed"]), (2, 1))
        self.assertEqual(sum(result["issues"].values()), 3)
        self.assertFalse(successful(result))

    def test_multiline_text_and_quoted_comma(self):
        result = audit(StringIO(HEADER + 'Sports,4,,"Light, and\neasy to carry"\n'))
        self.assertEqual(result["counts"]["Sports"][4], 1)
        self.assertFalse(successful(result))  # Missing three categories.

    def test_short_and_long_rows(self):
        rows = "Sports,5,Nice\nBeauty,4,Good,Texture,extra\n"
        result = audit(StringIO(HEADER + rows))
        self.assertEqual(result["issues"]["Wrong number of fields"], 2)
        self.assertEqual(result["passed"], 0)

    def test_missing_or_duplicate_headers(self):
        with self.assertRaisesRegex(ValueError, "review_body"):
            audit(StringIO("product_category,star_rating,review_headline\n"))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit(StringIO("star_rating,star_rating\n"))
        with self.assertRaisesRegex(ValueError, "customer_id"):
            audit(StringIO(HEADER), athena=True)

    def test_repeat_customers_are_valid_but_repeat_reviews_are_flagged(self):
        rows = ("r1,c17,Beauty,4,Good,,2013-01-01\n"
                "r2,c17,Electronics,3,Fine,,2013-02-01\n"
                "r1,c18,Apparel,5,Great,,2013-03-01\n")
        result = audit(StringIO(EXPORT + rows), athena=True)
        self.assertEqual(result["passed"], 2)
        self.assertEqual(result["issues"], {"Repeated review ID": 1})

    def test_missing_ids_and_private_fields(self):
        rows = ("r345,,Apparel,4,,Private text,2013-05-07\n"
                ",c987,Sports,5,More private text,,2013-05-08\n")
        result = audit(StringIO(EXPORT + rows), athena=True)
        self.assertEqual(result["issues"], {"Missing customer ID": 1, "Missing review ID": 1})
        summary = report(result, athena=True)
        for value in ("r345", "c987", "Private text", "More private text"):
            self.assertNotIn(value, summary)


if __name__ == "__main__":
    unittest.main()
