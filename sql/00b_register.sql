-- Only use a dedicated directory of the original tab-separated US files.
-- Start with strings so a malformed rating or date can be counted as missing.
CREATE EXTERNAL TABLE ${raw_table} (
    marketplace string,
    customer_id string,
    review_id string,
    product_id string,
    product_parent string,
    product_title string,
    product_category string,
    star_rating string,
    helpful_votes string,
    total_votes string,
    vine string,
    verified_purchase string,
    review_headline string,
    review_body string,
    review_date string
)
ROW FORMAT DELIMITED
FIELDS TERMINATED BY '\t'
LINES TERMINATED BY '\n'
LOCATION '${raw_prefix}'
TBLPROPERTIES ('skip.header.line.count'='1')
