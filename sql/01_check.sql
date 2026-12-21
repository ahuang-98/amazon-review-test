-- A missing category should produce a zero rather than silently disappear.
WITH wanted(product_category) AS (
    VALUES ('Apparel'), ('Beauty'), ('Electronics'), ('Sports')
), observed AS (
    SELECT product_category, count(*) AS n_reviews
    FROM ${table}
    WHERE product_category IN ('Apparel', 'Beauty', 'Electronics', 'Sports')
    GROUP BY product_category
)
SELECT wanted.product_category AS product_category, coalesce(observed.n_reviews, 0) AS n_reviews
FROM wanted LEFT JOIN observed ON wanted.product_category = observed.product_category
ORDER BY wanted.product_category
