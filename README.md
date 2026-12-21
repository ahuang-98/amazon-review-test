# Predicting Amazon star ratings from review text

Andrew Huang · STAT 5293 · Fall 2026 · Professor Slavov

How well can a headline and review body predict one to five stars? I compare a single set of models across Apparel, Beauty, Electronics and Sports. The same customers stay together even when they review items in different categories.

## Results

<!-- results -->

Logistic regression had the highest validation macro-F1. On 18,843 reviews from 18,250 customers held out for testing, it predicted the exact rating 72.5% of the time and missed by 0.37 stars on average. Logistic regression scored 0.606 on test macro-F1, compared with 0.151 for the majority prediction. The difference was +0.455. Naive Bayes had the highest exact accuracy (75.3%). I chose macro-F1 because each star level receives equal weight, even when the most common rating dominates the test set.

Test macro-F1 for the selected model ranged from 0.5652 in Electronics (n = 3,090) to 0.6246 in Apparel (n = 5,827), a gap of 0.0594.

[Read the final PDF](reports/Andrew_Huang_STAT5293_Final_Report.pdf) · [Tables](reports/tables) · [Figures](reports/figures)

<!-- end-results -->

## Design

I use the US Amazon Customer Reviews schema from the [course dataset](https://www.kaggle.com/datasets/cynthiarempel/amazon-us-customer-reviews-dataset). Athena queries the four categories in S3, using Parquet for population counts, exact and approximate distinct IDs, repeated review IDs, missing values, rating distributions, review lengths and annual summaries. I compare HyperLogLog estimates with exact counts, using signed relative error within each category.

The default review-ID hash keeps about 1% of eligible reviews. Each needs a rating from 1 to 5, a customer ID, a review ID and at least one text field. I remove identical records, reject conflicting review IDs and split on a separate hash of customer ID (80% training, 10% validation, 10% test in expectation). Products can recur between splits. Ratings are a proxy for sentiment, and some authors state their rating in the text.

The majority classifier, multinomial Naive Bayes, balanced logistic regression and LightGBM share the same split. Only review text enters the learned features. The text models use training-fitted TF-IDF, with truncated SVD before LightGBM. The model with the highest validation macro-F1 is selected before evaluation. I report accuracy, weighted and macro-F1, star-distance MAE, confusion matrices and a paired customer bootstrap interval versus the majority baseline. A secondary score groups predictions and labels into 1–2, 3 and 4–5 stars. The learning curve uses logistic regression and validation data only.

## Check the results offline

The repository uses a source layout and editable installation. Run from the project root. Use a fresh working copy for a new run. With Python 3.13 and [uv](https://docs.astral.sh/uv/getting-started/installation/), the offline suite needs neither Amazon data nor credentials.

```bash
uv sync --locked
uv run --locked python -m pytest -q
uv run --locked python -m amazon_review_sentiment.publish --check-results
```

The last command reads the aggregate files in `reports/tables/`. It checks the model choice and subgroup counts, then reconstructs accuracy, F1, MAE and the three-band score from the confusion matrices. The original customer-level records are required to repeat the bootstrap.

The original four-column input checks also work with the Python standard library.

```bash
python3 analyze_reviews.py
python3 audit_reviews.py
python3 -m unittest -v
```

## Reproduce the AWS run

I ran the analysis from a SageMaker JupyterLab terminal in AWS Academy Learner Lab. The earlier `dsoaws` and `hw4_reviews` tables contained different categories. I downloaded the four US TSV files from Kaggle into a new private S3 prefix, registered them with Athena and built a category-partitioned Parquet table. The [run record](reports/tables/run_record.json) identifies the resulting table and the queries used. A different lab account can rebuild it with its own bucket and table names.

In a Git clone on the notebook instance, first make a source-only copy to keep the published results intact. Start from the repository root and use a fresh destination directory.

```bash
RUN_DIR=$(mktemp -d ../review-reproduction.XXXXXX)
git archive HEAD -- . ':(exclude)reports' | tar -x -C "$RUN_DIR"
cd "$RUN_DIR"
```

Use the Learner Lab role and a private bucket in the same region. These steps follow routes D and C in [Athena and S3 setup](docs/athena.md). They transfer several gigabytes and run Athena queries. If the four files are already in a dedicated S3 prefix, skip the fetch command.

```bash
bash scripts/setup.sh
export AWS_DEFAULT_REGION=us-east-1
export AWS_REGION="$AWS_DEFAULT_REGION"
aws sts get-caller-identity >/dev/null && echo "Lab role is active"
read -r -p "Private S3 results bucket name: " BUCKET
.venv/bin/python scripts/fetch_categories.py --bucket "$BUCKET"
```

Once all four files are verified, paste just the printed `s3://…/` prefix at the next prompt. The pipeline checks that all four raw and converted row counts match before running the analysis.

```bash
read -r -p "S3 URI of the four TSVs: " RAW
bash scripts/run_pipeline.sh --bucket "$BUCKET" --raw-prefix "$RAW" --modulus 100
```

Inspect the validation scores and rating support under `reports/tables/`. If the local analysis failed after an export, use `bash scripts/run_pipeline.sh --reuse` before final evaluation. When the choice is fixed, run the final step once.

```bash
bash scripts/finish.sh
```

This verifies export hashes and tests, scores all frozen models, generates the PDF, updates this summary and creates a GitHub archive. Running the final step again uses saved test tables. To classify a new review on the same machine, load only a model bundle you created yourself.

```bash
.venv/bin/python -m amazon_review_sentiment.predict --headline "Good fit" --body "Very comfortable, but the sleeves are a little long."
```

## Files

| Location | Purpose |
| --- | --- |
| `sql/` and `src/amazon_review_sentiment/ingest.py` | Parameterized Athena SQL, optional raw registration and Parquet conversion, export manifest |
| `analyze_reviews.py` and `audit_reviews.py` | Original parsing, text cleaning, schema checks and small CSV audit |
| `src/amazon_review_sentiment/eda.py` and `sample.py` | Reconciled population summaries, sampling checks and customer partitions |
| `configs/config.yaml` and `src/amazon_review_sentiment/train.py` | Prespecified model settings, training, validation and fit times |
| `src/amazon_review_sentiment/evaluate.py` and `predict.py` | Held-out comparison, subgroup diagnostics, uncertainty and prediction |
| `notebooks/` | Optional read-only views of the aggregate results, with no saved cell output |
| `tests/`, root test files and `.github/workflows/ci.yml` | Unit and offline integration coverage, repeated on push and pull request |
| `src/amazon_review_sentiment/report.py` and `publish.py` | Report narrative, figures, reproducibility checks and export |

The private `data/` and `models/` folders stay out of Git. The public run record contains query sizes and timing where available, plus offline test counts. Remote CI outcomes are available in [GitHub Actions](https://github.com/ahuang-98/amazon-review-test/actions).

## References

- STAT 5293 v2 project template and Lectures 11, 15, 18, 19, 22–24.
- [Athena CTAS](https://docs.aws.amazon.com/athena/latest/ug/create-table-as.html), [Trino HyperLogLog](https://trino.io/docs/current/functions/hyperloglog.html) and [binary functions](https://trino.io/docs/current/functions/binary.html).
- [scikit-learn text features](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction), [F1 averaging](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html) and [LightGBM classifier](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMClassifier.html).
