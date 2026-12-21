-- Remainder zero works for negative hashes too. No abs() on a signed minimum.
WITH base AS (
    SELECT trim(CAST(review_id AS varchar)) AS review_id,
           trim(CAST(customer_id AS varchar)) AS customer_id,
           trim(CAST(product_id AS varchar)) AS product_id,
           product_category,
           TRY_CAST(trim(CAST(star_rating AS varchar)) AS integer) AS star_rating,
           review_headline, review_body,
           TRY_CAST(trim(CAST(review_date AS varchar)) AS date) AS review_date
    FROM ${table}
    WHERE product_category IN ('Apparel', 'Beauty', 'Electronics', 'Sports')
)
SELECT review_id, customer_id, product_id, product_category, star_rating,
       review_headline, review_body, review_date
FROM base
WHERE star_rating BETWEEN 1 AND 5
  AND customer_id <> '' AND review_id <> ''
  AND (coalesce(trim(review_headline), '') <> '' OR coalesce(trim(review_body), '') <> '')
  AND mod(from_big_endian_64(xxhash64(to_utf8(review_id))), ${modulus}) = 0
