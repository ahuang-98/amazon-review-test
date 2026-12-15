"""Check the review data and text preparation steps."""

import unittest
from io import StringIO

from analyze_reviews import SAMPLE, clean_text, parse_rating, summarize

HEADER = "product_category,star_rating,review_headline,review_body\n"


class ReviewTests(unittest.TestCase):
    def test_keep_all_five_ratings(self):
        self.assertEqual([parse_rating(s) for s in "12345"], [1, 2, 3, 4, 5])

    def test_invalid_ratings(self):
        for value in ("0", "6", "2.5", "", "five"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_rating(value)

    def test_whitespace_and_negation(self):
        self.assertEqual(clean_text("  Fit  ", "Not\t good!\n"), "Fit Not good!")

    def test_missing_column(self):
        with self.assertRaisesRegex(ValueError, "star_rating"):
            summarize(StringIO(HEADER.replace("star_rating,", "")))

    def test_blank_review(self):
        with self.assertRaisesRegex(ValueError, "missing category or review text"):
            summarize(StringIO(HEADER + "Sports,4, , \n"))

    def test_bad_rating_in_csv(self):
        with self.assertRaisesRegex(ValueError, "Line 2"):
            summarize(StringIO(HEADER + "Apparel,7,Fit,Too short\n"))

    def test_quoted_comma_and_missing_headline(self):
        rows = 'Sports,3,,"Light, but too small"\nSports,5,Great,Good fit\n'
        counts, average = summarize(StringIO(HEADER + rows))["Sports"]
        self.assertEqual(dict(counts), {3: 1, 5: 1})
        self.assertEqual(average, 3.5)

    def test_sample_file(self):
        with SAMPLE.open(encoding="utf-8", newline="") as source:
            groups = summarize(source)
        self.assertEqual(set(groups), {"Apparel", "Beauty", "Electronics", "Sports"})
        self.assertEqual(sum(sum(counts.values()) for counts, _ in groups.values()), 20)
        self.assertEqual(groups["Beauty"], ({3: 1, 4: 2, 5: 2}, 10.4))


if __name__ == "__main__":
    unittest.main()
