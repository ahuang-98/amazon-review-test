-- Work at category level. Distinct customers can appear in more than one category.
-- Separate the large distinct operations so none groups on review text.
WITH base AS (
    SELECT product_category,
           nullif(trim(CAST(review_id AS varchar)), '') AS rid,
           nullif(trim(CAST(customer_id AS varchar)), '') AS cid,
           nullif(trim(CAST(product_id AS varchar)), '') AS pid,
           TRY_CAST(trim(CAST(star_rating AS varchar)) AS integer) AS stars,
           nullif(trim(review_headline), '') AS headline,
           nullif(trim(review_body), '') AS body_text,
           TRY_CAST(trim(CAST(review_date AS varchar)) AS date) AS review_day
    FROM ${table}
    WHERE product_category IN ('Apparel', 'Beauty', 'Electronics', 'Sports')
), quality AS (
    SELECT product_category,
           count(*) AS n_reviews,
           count(rid) AS nonblank_review_ids,
           count_if(cid IS NULL) AS missing_customer_ids,
           count_if(pid IS NULL) AS missing_product_ids,
           count_if(rid IS NULL) AS missing_review_ids,
           count_if(headline IS NULL) AS missing_headlines,
           count_if(body_text IS NULL) AS missing_bodies,
           count_if(headline IS NULL AND body_text IS NULL) AS missing_text,
           count_if(stars IS NULL OR stars NOT BETWEEN 1 AND 5) AS invalid_ratings,
           count_if(review_day IS NULL) AS missing_dates,
           count_if(stars BETWEEN 1 AND 5 AND cid IS NOT NULL AND rid IS NOT NULL
                    AND (headline IS NOT NULL OR body_text IS NOT NULL)) AS eligible_reviews
    FROM base GROUP BY product_category
), review_counts AS (
    SELECT product_category, count(DISTINCT rid) AS unique_review_ids
    FROM base GROUP BY product_category
), customer_counts AS (
    SELECT product_category, count(DISTINCT cid) AS unique_customers,
           approx_distinct(cid) AS approx_customers
    FROM base GROUP BY product_category
), product_counts AS (
    SELECT product_category, count(DISTINCT pid) AS unique_products,
           approx_distinct(pid) AS approx_products
    FROM base GROUP BY product_category
)
SELECT product_category, n_reviews, nonblank_review_ids, unique_review_ids,
       nonblank_review_ids - unique_review_ids AS duplicate_review_rows,
       unique_customers, approx_customers, unique_products, approx_products,
       missing_customer_ids, missing_product_ids, missing_review_ids, missing_headlines,
       missing_bodies, missing_text, invalid_ratings, missing_dates, eligible_reviews
FROM quality
JOIN review_counts USING (product_category)
JOIN customer_counts USING (product_category)
JOIN product_counts USING (product_category)
ORDER BY product_category
