-- Year 0 preserves undated or unparseable records for reconciliation.
WITH base AS (
    SELECT product_category,
           coalesce(year(TRY_CAST(trim(CAST(review_date AS varchar)) AS date)), 0) AS review_year,
           TRY_CAST(trim(CAST(star_rating AS varchar)) AS integer) AS stars
    FROM ${table}
    WHERE product_category IN ('Apparel', 'Beauty', 'Electronics', 'Sports')
)
SELECT product_category, review_year, count(*) AS n_reviews,
       count_if(stars BETWEEN 1 AND 5) AS valid_ratings,
       avg(CASE WHEN stars BETWEEN 1 AND 5 THEN stars END) AS mean_rating,
       count_if(stars = 5) AS five_star_reviews
FROM base
GROUP BY product_category, review_year
ORDER BY product_category, review_year
