# Athena and S3

For the analysis reported here, I followed route D to fetch the files and route C to build Parquet. The earlier course tables did not cover these categories. The [README](../README.md) gives the commands in order. The source check in section 1 is only needed to reuse an existing table.

Run commands from the repository root in a SageMaker JupyterLab terminal, after
`bash scripts/setup.sh`. The scripts use the active lab role. Keep credentials,
query results and S3 paths private. Do not change bucket permissions. Check the
Learner Lab balance before scanning the four categories.

## 1. Locate the source

In the AWS console, select the region used for class. Open Athena → Query editor
→ Data → AwsDataCatalog. Look under `dsoaws` for `amazon_reviews_parquet`.
Use the table details in Glue to verify Parquet storage and the
`product_category` partition key. Find an existing **private** S3 bucket in that
region for results. Keep it separate from the table's input folder.

Set the variables below once per terminal. Replace the example bucket name
with your bucket name alone. Change the region if necessary.

```bash
export AWS_DEFAULT_REGION=us-east-1
export AWS_REGION="$AWS_DEFAULT_REGION"
export BUCKET=your-private-lab-bucket
aws sts get-caller-identity >/dev/null && echo 'Lab role is active'
bash scripts/download_data.sh --bucket "$BUCKET" --check-only
```

The check uses one Athena query and prints a count for each category. It
stops for missing or zero counts. If the table has another name, append
`--database my_database --table my_parquet_table` to both the check and run
commands. For a different Athena workgroup, append `--workgroup my_group`.
If the workgroup uses Athena managed results, replace `--bucket "$BUCKET"`
with `--managed` when accessing an existing table.

## 2. Choose one route

**A. All four categories are present in Parquet.** Run this once.

```bash
bash scripts/run_pipeline.sh --bucket "$BUCKET"
```

**B. An existing TSV table contains all four categories.** Use its actual
two-part name. This route checks counts and creates a new Parquet table.

```bash
bash scripts/run_pipeline.sh --bucket "$BUCKET" --tsv-table dsoaws.amazon_reviews_tsv
```

**C. Only raw S3 files are available.** Use a dedicated private prefix
containing the four original US files, each with a header. Accepted formats
are plain TSV and gzip-compressed TSV. Do not include ZIPs, mixed datasets,
query results or duplicate copies. In S3, open the folder and copy its S3 URI.
Replace the value below with that URI.

```bash
export RAW="s3://$BUCKET/mle-v2/raw/"
bash scripts/run_pipeline.sh --bucket "$BUCKET" --raw-prefix "$RAW"
```

**D. Files are missing from the lab.** Try the helper below only when you need
to fetch new data. It transfers gigabytes and requires Kaggle access. Use the
printed prefix in route C after all four files finish.

```bash
.venv/bin/python scripts/fetch_categories.py --bucket "$BUCKET"
```

If Kaggle blocks the automated download, open the course's
[Amazon US Customer Reviews mirror](https://www.kaggle.com/datasets/cynthiarempel/amazon-us-customer-reviews-dataset).
Download the individual `amazon_reviews_us_CATEGORY_v1_00.tsv` files for
Apparel, Beauty, Electronics and Sports. Extract individual ZIPs. In S3, open
the private bucket, create a **new** folder, choose Upload → Add files, select
the four TSVs and wait for all uploads to succeed. Use route C.

Routes B and C use a workgroup with S3 results. They create a database
`mle_v2_ah` if needed, unique table names and a fresh Athena CTAS destination.
The scripts compare raw and Parquet row counts before proceeding. Record the
printed Parquet table name so you can use route A later. Keep the CTAS data
under the S3 results location for as long as you need the table. If a build
fails, inspect its query history and existing output before trying again.

## 3. Check the outputs

Athena examines the full categories. Python reads four small aggregate
exports and a deterministic review sample. Each complete export replaces the
five files below and records SHA-256 digests in `data/athena.json`. A missing
or changed export stops training. Keep the entire `data/` directory out of Git.

| SQL statement | Saved under data/ | Meaning |
| --- | --- | --- |
| 01_check | check.csv | Exact row counts including invalid records |
| 02_counts | counts.csv | ID quality, exact distinct counts, HyperLogLog estimates and eligible records |
| 03_eda | eda.csv | Rating groups, missing text and nonblank body lengths |
| 04_yearly | yearly.csv | Annual counts, mean valid rating and five-star counts |
| 05_sample | reviews.csv | Private eight-column modeling sample |

The sample uses the zero remainder of the signed xxHash64 value of each trimmed
review ID modulo 100. This gives roughly 1% of eligible records. Eligibility
requires a 1–5 star rating, both customer and review IDs, and a nonblank
headline or body. Set `--modulus 200` for about 0.5% or `--modulus 50` for
about 2% before fitting, if resource limits or sparse groups warrant a change.
Smaller samples reduce local memory and transfer, but Athena still reads the
source columns. A duplicate count means extra rows per nonblank review ID
within each category. The ID estimates use `approx_distinct` and the median
and 90th percentile use `approx_percentile`. Year 0 marks an absent or
unparseable date. Rating 0 marks an absent or invalid rating.

A normal run prints scan volumes and durations for each query. Those numbers
exclude other lab usage. After the exports finish, the pipeline also runs EDA
and training. If only the local stages fail, address the error and use
`bash scripts/run_pipeline.sh --reuse` to avoid another scan. Inspect
`reports/tables/validation.csv` and `reports/tables/split_support.csv`
before `bash scripts/finish.sh`.

## If the role cannot run queries from the terminal

1. Open Athena in the browser. In Query editor → Settings, choose a dedicated
   private result folder outside the source if one is needed. Respect enforced
   workgroup settings. Use the same region and AwsDataCatalog.
2. In the terminal, run `bash scripts/download_data.sh --write-sql`. Add the
   same table or rebuild options as above. This makes no AWS calls. Note the
   table name and `data/sql/` subfolder printed by the command. Use the
   rendered files there. The top-level `sql/` files contain template variables.
3. Run each rendered file in filename order, one statement at a time. If you
   requested a rebuild, stop if any count from `00b_verify` is zero. Check the
   Parquet counts from `01_check` agree with the raw counts. Run each
   remaining SELECT and save the five CSVs using the mapping above.
4. Download CSV results and upload them unchanged to `data/` using JupyterLab.
   Do not open reviews in spreadsheet software. For a large result in S3, use
   the exact object URI from Athena's query details in
   `aws s3 cp s3://bucket/results/query-id.csv data/reviews.csv`.
5. Run the following with the **actual Parquet** database and table shown in
   step 2. Include the original `--modulus` and region if changed. This records
   a manual export, without fabricated query statistics, and starts analysis.

```bash
bash scripts/run_pipeline.sh --from-csv --database dsoaws --table amazon_reviews_parquet
```

For an expired role, restart the lab and reopen the notebook. For
`TABLE_NOT_FOUND`, check the selected region, database and table. For a missing
category, inspect the S3 files and Glue partitions first. For `AccessDenied`,
verify you are using your lab role and a permitted private bucket. If access
is still blocked, use the manual workflow or contact the instructor.

### References

- STAT 5293, Lectures 11 and 22–23, and the v2 project template, appendix.
- [AWS Athena CTAS and partitioning](https://docs.aws.amazon.com/athena/latest/ug/create-table-as.html)
- [S3 query results](https://docs.aws.amazon.com/athena/latest/ug/querying-finding-output-files.html)
  and [Athena managed results](https://docs.aws.amazon.com/athena/latest/ug/managed-results.html)
- [Trino HyperLogLog](https://trino.io/docs/current/functions/hyperloglog.html),
  [aggregate functions](https://trino.io/docs/current/functions/aggregate.html)
  and [binary functions](https://trino.io/docs/current/functions/binary.html)
