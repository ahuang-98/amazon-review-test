-- Athena chooses a new location under the query results prefix for this CTAS.
-- Keep the partition column last in the SELECT.
CREATE TABLE ${table}
WITH (
    format = 'PARQUET',
    write_compression = 'SNAPPY',
    partitioned_by = ARRAY['product_category']
) AS
SELECT marketplace, CAST(customer_id AS varchar) AS customer_id,
       review_id, product_id, product_parent, product_title,
       TRY_CAST(trim(CAST(star_rating AS varchar)) AS integer) AS star_rating,
       TRY_CAST(helpful_votes AS integer) AS helpful_votes,
       TRY_CAST(total_votes AS integer) AS total_votes,
       vine, verified_purchase, review_headline, review_body,
       CAST(year(TRY_CAST(trim(CAST(review_date AS varchar)) AS date)) AS integer) AS "year",
       TRY_CAST(trim(CAST(review_date AS varchar)) AS date) AS review_date,
       product_category
FROM ${raw_table}
WHERE product_category IN ('Apparel', 'Beauty', 'Electronics', 'Sports')
