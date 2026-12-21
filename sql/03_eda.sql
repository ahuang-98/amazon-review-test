-- Group 0 holds missing/invalid ratings. Null body lengths are excluded by aggregates.
WITH base AS (
    SELECT product_category,
           TRY_CAST(trim(CAST(star_rating AS varchar)) AS integer) AS stars,
           nullif(trim(review_headline), '') AS headline,
           nullif(trim(review_body), '') AS body_text
    FROM ${table}
    WHERE product_category IN ('Apparel', 'Beauty', 'Electronics', 'Sports')
), lengths AS (
    SELECT product_category, CASE WHEN stars BETWEEN 1 AND 5 THEN stars ELSE 0 END AS star_rating,
           headline, cardinality(regexp_split(body_text, '\s+')) AS body_words
    FROM base
)
SELECT product_category, star_rating, count(*) AS n_reviews,
       count_if(headline IS NULL) AS missing_headlines,
       count_if(body_words IS NULL) AS missing_bodies,
       count_if(headline IS NULL AND body_words IS NULL) AS missing_text,
       avg(body_words) AS mean_body_words,
       approx_percentile(body_words, 0.50) AS median_body_words,
       approx_percentile(body_words, 0.90) AS p90_body_words
FROM lengths
GROUP BY product_category, star_rating
ORDER BY product_category, star_rating
