"""Write the STAT 5293 report from measured results, never from example scores."""
import json
from pathlib import Path

import pandas as pd

from .layout import Document, GRAY


def fmt(value):
    return "–" if pd.isna(value) else f"{value:.3f}"


def write(root: Path, meta, checks, target: Path):
    tables, figures = root / "reports/tables", root / "reports/figures"

    def read(name):
        return pd.read_csv(tables / f"{name}.csv")

    counts = read("counts")
    counts_by_cat = counts.set_index("product_category")
    split = read("split_counts")
    support = read("split_support")
    validation, overall = read("validation"), read("test_overall")
    exp = json.loads((tables / "experiment.json").read_text())
    audit = json.loads((tables / "sample.json").read_text())
    selected = exp["selected"]
    trees = exp["models"]["LightGBM"]
    logistic = exp["models"]["Logistic regression"]
    nb = exp["models"]["Naive Bayes"]

    def chosen(name):
        table = read(name)
        return table.loc[table.model == selected]

    test = overall.set_index("model").loc[selected]
    dummy = overall.set_index("model").loc["Dummy"]
    b = read("bootstrap").iloc[0]
    cats = chosen("test_by_category").sort_values("macro_f1", ascending=False)
    high, low = cats.iloc[0], cats.iloc[-1]
    total, eligible = int(counts.n_reviews.sum()), int(counts.eligible_reviews.sum())
    gap = high.macro_f1 - low.macro_f1
    delta = test.macro_f1 - dummy.macro_f1
    example = audit["example"]
    strong = (f"{selected} scored {test.macro_f1:.3f} on test macro-F1, compared with "
              f"{dummy.macro_f1:.3f} for the majority prediction. The difference was {delta:+.3f}.")
    intro = (f"{selected} had the highest validation macro-F1. On {int(test.n):,} reviews from "
             f"{b.n_customers:,.0f} customers held out for testing, it predicted the exact rating "
             f"{test.accuracy:.1%} of the time and missed by {test.mae:.2f} stars on average.")
    contrast = (f"Test macro-F1 for the selected model ranged from {low.macro_f1:.4f} in {low.product_category} "
                f"(n = {int(low.n):,}) to {high.macro_f1:.4f} in {high.product_category} "
                f"(n = {int(high.n):,}), a gap of {gap:.4f}.")
    accuracy_leader = overall.loc[overall.accuracy.idxmax()]
    decision = (f"{accuracy_leader.model} had the highest exact accuracy ({accuracy_leader.accuracy:.1%}). "
                "I chose macro-F1 because each star level receives equal weight, even when the "
                "most common rating dominates the test set.")
    d = Document("Predicting Amazon star ratings from review text", fixture=meta["mode"] == "fixture")
    d.page("01   /   Research question", "Predicting Amazon star ratings from text")
    d.p("Andrew Huang   •   Machine Learning Engineering for Statistics   •   Project v2", 10.7,
        bold=True, pad=18)
    d.p("Can a review’s headline and body predict a one-to-five-star rating? "
        "I compared four models on the same reviews, then asked how well each performed "
        "in Apparel, Beauty, Electronics and Sports.", 12.8, pad=16)
    d.note(intro)
    d.h("How much does the text add?")
    d.p(strong + " " + decision)
    d.table(["Model", "Validation F1¹", "Test F1¹", "Exact rating", "MAE (stars)"],
            [[r.model, fmt(validation.set_index("model").loc[r.model, "macro_f1"]),
              fmt(r.macro_f1), f"{r.accuracy:.1%}", f"{r.mae:.2f}"] for r in overall.itertuples()],
            [32, 19, 14, 18, 17], selected, rh=26)
    d.p("¹ Macro-average across all five ratings. The highlighted model was selected on validation data, "
        "before computing test scores. MAE measures the average distance from the observed rating.",
        9.3, color=GRAY, pad=12)
    d.h("Does performance carry across categories?")
    d.p(contrast + " I trained each candidate on the four categories together, then measured "
        "its performance separately within each category.")
    d.h("What the ratings measure")
    d.p("A reviewer can like a product but give it three stars because it arrived late. "
        "A star rating is a useful proxy for sentiment, but it combines several judgments. "
        "Predicting the exact rating is a stricter task than identifying a favorable review.")
    d.p(f"The full-data analysis covered {total:,} rows. The supervised comparison used "
        f"{audit['retained']:,} sampled reviews after duplicate checks.", 10.2, bold=True)

    d.page("02   /   Data engineering", "From the S3 table to eligible reviews")
    rebuild = meta["source_type"] == "rebuilt_parquet"
    origin = ("I loaded the four US Amazon Customer Reviews files from Kaggle into S3, "
              "converted the TSVs to category-partitioned, Snappy-compressed Parquet "
              "and checked that the raw and converted counts matched." if rebuild else
              "I queried an existing Parquet table and checked that all four categories had records.")
    d.p("I ran the project in AWS Academy Learner Lab using a SageMaker JupyterLab terminal. "
        "I checked the lab role with the AWS CLI and used uv to install the Python package from its "
        "lockfile. " + origin + " Athena summarized the full collection on S3. Only aggregate tables "
        "and a review sample entered the Python analysis.")
    d.h("Record structure")
    d.p("Each row has a marketplace, customer and review IDs, product ID and parent, title, category, "
        "star rating, helpful and total votes, Vine and verified-purchase flags, a headline, body and date. "
        "I kept the IDs for sampling and overlap checks. Votes can arrive after submission, so "
        "I excluded them and all other metadata from prediction.")
    d.note(f"Example from the training set   •   {example['category']}   •   {example['stars']} of 5 stars   •   "
           f"{example['words']:,} words in the headline and body combined. I omitted customer identifiers and review text.")
    d.h("Coverage and missing fields")
    d.table(["Category", "All rows", "Eligible", "No title¹", "No body", "No text", "Bad stars"],
            [[r.product_category, f"{r.n_reviews:,}", f"{r.eligible_reviews:,}", f"{r.missing_headlines:,}",
              f"{r.missing_bodies:,}", f"{r.missing_text:,}", f"{r.invalid_ratings:,}"]
             for r in counts.itertuples()], [17, 16, 16, 13, 13, 12, 13])
    d.p(f"¹ Title here means review headline. A blank headline or body alone is allowed. "
        f"{eligible:,} rows ({eligible/total:.2%}) had a valid rating, both required IDs and some text. "
        f"{counts.missing_review_ids.sum():,} lacked a review ID and {counts.missing_customer_ids.sum():,} "
        "lacked a customer ID. Problems may overlap.", 9.6, color=GRAY)
    d.h("Exact versus approximate counts")
    d.table(["Category", "Customers", "HLL estimate", "Products", "HLL estimate", "Extra IDs"],
            [[r.product_category, f"{r.unique_customers:,}", f"{r.approx_customers:,}",
              f"{r.unique_products:,}", f"{r.approx_products:,}", f"{r.duplicate_review_rows:,}"]
             for r in counts.itertuples()], [18, 17, 18, 15, 18, 14])
    errors = counts[["customer_relative_error", "product_relative_error"]].abs()
    d.p(f"Athena’s approx_distinct estimates cardinality with HyperLogLog (HLL). Across categories, "
        f"the largest absolute relative errors were {errors.iloc[:,0].max():.2%} for customers and "
        f"{errors.iloc[:,1].max():.2%} for products. Customers can recur across categories. Extra IDs count "
        "rows beyond the first occurrence of each nonblank review ID within a category.")

    d.page("03   /   Exploratory analysis", "Ratings, review length and time")
    rates = counts.sort_values("five_star_share")
    r0, r1 = rates.iloc[0], rates.iloc[-1]
    d.p(f"Five-star reviews made up {r1.five_star_share:.1%} of valid ratings in {r1.product_category} "
        f"and {r0.five_star_share:.1%} in {r0.product_category}. The difference was "
        f"{100*(r1.five_star_share-r0.five_star_share):.1f} percentage points. A single majority guess "
        "can therefore have different accuracy across categories.")
    d.image(figures / "rating_and_length.png", 209)
    lens = read("rating_distribution").query("star_rating > 0").dropna(subset=["median_body_words"])
    if not lens.empty:
        l = lens.loc[lens.median_body_words.idxmax()]
        d.p(f"The largest estimated median was {l.median_body_words:,.0f} words for "
            f"{int(l.star_rating)}-star {l.product_category} reviews. Athena estimated medians and 90th "
            "percentiles from nonblank review bodies. Headline words are excluded from this plot.", 10.1)
    d.h("How the mix changed over time")
    d.image(figures / "yearly.png", 198)
    annual = read("yearly").query("review_year > 0").groupby("review_year").sum(numeric_only=True)
    trend = (f"Volume peaked in {int(annual.n_reviews.idxmax())} at {annual.n_reviews.max():,} reviews. "
             if len(annual) else "No valid years were available. ")
    recent = annual[annual.valid_ratings > 0].tail(5)
    if len(recent) > 1:
        shares = recent.five_star_reviews / recent.valid_ratings
        trend += (f"Across the four categories, five-star ratings accounted for {shares.iloc[0]:.1%} "
                  f"in {shares.index[0]} and {shares.iloc[-1]:.1%} in {shares.index[-1]}. ")
    d.p(trend + "Category mix and partial years can affect this comparison. The customer split "
        "does not test performance in a future year.", 10.1)

    d.page("04   /   Experimental design", "Assigning each customer to one split")
    modulus = meta["modulus"]
    copies = (f"I removed {audit['duplicates_removed']:,} identical copies." if audit["duplicates_removed"]
              else "I found no identical copies.")
    d.p(f"I selected review IDs whose signed 64-bit xxHash had remainder zero modulo {modulus}. "
        f"This targets {1/modulus:.2%} of eligible IDs. The export contained {audit['exported']:,} rows "
        f"({audit['exported']/eligible:.3%} of eligible rows). {copies} I also checked for conflicting "
        "records with a shared review ID.")
    d.p("A separate eight-byte BLAKE2b digest of each customer ID, read as an unsigned big-endian "
        "integer modulo 100, assigned buckets 0–79 to training, 80–89 to validation and 90–99 to test. "
        "A customer’s assignment stayed fixed across categories.")
    d.table(["Category", "Training", "Validation", "Test", "All"],
            [[r.product_category, f"{r.train:,}", f"{r.validation:,}", f"{r.test:,}",
              f"{r.train+r.validation+r.test:,}"] for r in split.itertuples()] +
            [["All reviews"] + [f"{split[s].sum():,}" for s in ("train", "validation", "test")] +
             [f"{audit['retained']:,}"]], [25,19,19,18,19], "All reviews")
    customers = audit["customers"]
    d.note(f"Distinct customers numbered {customers['train']:,} in training, {customers['validation']:,} "
           f"in validation and {customers['test']:,} in test. The overlap check found "
           f"{audit['overlapping_customers']:,} customers in multiple splits.")
    d.h("Rating counts within each split")
    stars = [str(k) for k in range(1, 6)]
    by_star = support.groupby("split")[stars].sum()
    d.table(["Split", "1 star", "2 stars", "3 stars", "4 stars", "5 stars"],
            [[s.capitalize()] + [f"{n:,}" for n in by_star.loc[s]] for s in ("train", "validation", "test")],
            [20,16,16,16,16,16])
    mode = by_star.loc["train"].idxmax()
    d.p(f"The most common training rating was {mode} out of 5, accounting for "
        f"{by_star.loc['train',mode]/by_star.loc['train'].sum():.1%} of training rows. "
        "The dummy model assigns that rating to every review. I kept the observed distribution in validation and test.")
    d.h("Text features")
    d.p("I joined headline and body, normalized whitespace and kept negations. The vectorizer lowercases "
        "text, takes word unigrams and bigrams and ignores terms found in fewer than two training documents. "
        "It uses sublinear term frequency, smoothed inverse document frequency and L2 normalization. "
        f"The training vocabulary contained {exp['vocabulary_size']:,} features under a {exp['tfidf']['max_features']:,}-term cap. "
        "Validation and test reviews only used the fitted transformation.")

    d.page("05   /   Model selection", "Choosing a classifier on validation data")
    d.p(f"I compared a majority guess, multinomial Naive Bayes (smoothing {nb['alpha']}), multinomial logistic "
        f"regression (C = {logistic['C']:g}, L-BFGS) and LightGBM. The last two used inverse-frequency class weights. "
        f"LightGBM used {exp['svd_components']} training-fitted singular components of TF-IDF, {trees['n_estimators']} boosting "
        f"rounds, a learning rate of {trees['learning_rate']} and at most {trees['num_leaves']} leaves per tree. These comparisons include "
        "the effects of representation and weighting.")
    d.table(["Model", "Accuracy", "Macro-F1", "Weighted F1", "Features", "Fit (s)"],
            [[r.model, fmt(r.accuracy), fmt(r.macro_f1), fmt(r.weighted_f1),
              f"{r.n_features:,}", f"{r.fit_seconds:.2f}"] for r in validation.itertuples()],
            [27,14,15,17,14,13], selected)
    d.p(f"The shared TF-IDF step took {exp['vectorizer_seconds']:.2f} seconds, excluded from the fit "
        "column. LightGBM’s time includes dimensionality reduction. Times depend on machine load.", 9.4, color=GRAY)
    d.h("What additional training data changed")
    d.image(figures / "learning_curve.png", 163)
    curve = read("learning_curve").sort_values("fraction")
    d.p("For logistic regression I refitted the vocabulary and model on nested, rating-stratified "
        "subsets, holding validation reviews fixed. The change in macro-F1 from one quarter to all "
        f"training reviews was {curve.iloc[-1].macro_f1-curve.iloc[0].macro_f1:+.3f}. "
        "Each point represents one subset, so the curve does not quantify sampling variability.")
    d.h("Decision rule")
    vbest = validation.loc[validation.model.eq(selected), "macro_f1"].iloc[0]
    d.p("For each star, F1 is the harmonic mean of precision and recall. I averaged these scores over "
        "the five fixed labels, assigning zero to undefined scores. Weighted F1 instead uses the "
        "support of each true label. Exact ties favor the earlier model in the table.")
    d.note(f"{selected} led on validation macro-F1 ({vbest:.3f}). I fixed that choice and kept all "
           "four fitted pipelines unchanged for the test comparison.")

    d.page("06   /   Statistical evaluation", "Performance on unseen customers")
    d.p("All four models saw the same test reviews. Exact-rating accuracy counts a four-star review "
        "predicted as five the same as one predicted as one. Mean absolute error distinguishes "
        "those mistakes, assigning distances of one and three stars respectively.")
    d.table(["Model", "Accuracy", "Macro-F1", "Weighted F1", "MAE", "3-band F1"],
            [[r.model, fmt(r.accuracy), fmt(r.macro_f1), fmt(r.weighted_f1),
              fmt(r.mae), fmt(r.grouped_3_macro_f1)] for r in overall.itertuples()],
            [28,14,14,17,11,16], selected)
    d.p("For the last column, I mapped both ratings and predictions to negative (1–2), neutral (3) "
        "and positive (4–5), then recomputed macro-F1. This measures the same fitted models on a "
        "coarser scale. It does not evaluate a separately trained three-class classifier.", 9.7, color=GRAY)
    d.h("How certain is the difference from the baseline?")
    sign = ("The interval lies above zero." if b.ci_lower > 0 else
            "The interval lies below zero." if b.ci_upper < 0 else "The interval includes zero.")
    d.note(strong + f" A paired 95% bootstrap interval for the difference was "
           f"[{b.ci_lower:+.3f}, {b.ci_upper:+.3f}]. {sign}")
    d.p(f"I resampled {int(b.n_customers):,} test customers with replacement {int(b.replicates):,} times. "
        "For each draw, I kept all reviews for each drawn customer and recomputed both macro-F1 scores. "
        "The bounds are the 2.5th and 97.5th percentiles of the differences. This treats fitted models "
        "as fixed and does not account for dependence between customers reviewing the same product.")
    d.h(f"{selected} by star rating")
    by = chosen("test_by_star")
    d.table(["True rating", "Precision", "Recall", "F1", "Reviews"],
            [[str(r.star_rating), fmt(r.precision), fmt(r.recall), fmt(r.f1), f"{r.support:,}"]
             for r in by.itertuples()])
    by = by.loc[by.support.gt(0)]
    worst, best = by.loc[by.f1.idxmin()], by.loc[by.f1.idxmax()]
    d.p(f"F1 ranged from {worst.f1:.3f} for {int(worst.star_rating)}-star "
        f"reviews to {best.f1:.3f} for {int(best.star_rating)}-star reviews. The model correctly identified "
        f"{worst.recall:.1%} of the {int(worst.support):,} reviews rated {int(worst.star_rating)} out of 5.")

    d.page("07   /   Error analysis", "Which ratings did the models confuse?")
    d.p("Rows show the actual rating and columns show the prediction. Values are shares of each "
        "true rating, rounded to two decimals. The diagonal shows recall. A blank group has no support.")
    d.image(figures / "confusion_matrices.png", 374)
    cells = chosen("confusion")
    errors = cells[cells.actual.ne(cells.predicted)]
    n_errors = errors.n.sum()
    adjacent = errors.loc[errors.actual.sub(errors.predicted).abs().eq(1), "n"].sum()
    if n_errors:
        err = errors.loc[errors.n.idxmax()]
        message = (f"{selected} missed {n_errors:,} ratings. Of those errors, {adjacent:,} "
                   f"({adjacent/n_errors:.1%}) were off by one star. The most frequent wrong prediction "
                   f"was {int(err.predicted)} stars for an actual rating of {int(err.actual)} "
                   f"({int(err.n):,} reviews, {err.row_share:.1%} of that row).")
    else:
        message = f"{selected} made no errors on this test split. This calls for a leakage check on an independent sample."
    d.note(message)
    ratings = read("test_by_star").set_index(["model", "star_rating"])
    nb5, nb2, lr2 = (ratings.loc["Naive Bayes", 5], ratings.loc["Naive Bayes", 2],
                     ratings.loc["Logistic regression", 2])
    if nb5.support and nb2.support:
        d.h("Where accuracy and macro-F1 differ")
        d.p(f"Five-star reviews accounted for {nb5.support/test.n:.1%} of the test set. Naive Bayes "
            f"identified {nb5.recall:.1%} of them, but only {nb2.recall:.1%} of two-star reviews. "
            f"Logistic regression identified {lr2.recall:.1%} of two-star reviews. Macro-F1 gives "
            "that smaller group as much weight as the five-star group.")
    confusion = read("confusion")
    far = confusion.n.where((confusion.actual - confusion.predicted).abs() >= 2, 0).groupby(confusion.model).sum()
    results = overall.set_index("model")
    d.p(f"Logistic regression missed by two or more stars on {far['Logistic regression']:,} reviews, "
        f"compared with {far['Naive Bayes']:,} for Naive Bayes. Their mean absolute errors were "
        f"{results.loc['Logistic regression', 'mae']:.3f} and {results.loc['Naive Bayes', 'mae']:.3f} "
        "stars, respectively. Accuracy alone hides the size of these mistakes.")

    d.page("08   /   Subgroups", "Comparing categories and review lengths")
    d.p(contrast + " The chart compares each model within the same category, with five fixed labels.")
    d.image(figures / "category_scores.png", 203)
    d.h("Interpreting the gap")
    g, l = counts_by_cat.loc[high.product_category], counts_by_cat.loc[low.product_category]
    d.p(f"In the full collection, the five-star shares were {g.five_star_share:.1%} for {high.product_category} "
        f"and {l.five_star_share:.1%} for {low.product_category}. Nonblank review bodies averaged "
        f"{g.mean_body_words:.1f} and {l.mean_body_words:.1f} words, respectively. Rating mix, vocabulary "
        "and length vary together. These summaries alone cannot tell us what caused the score gap.")
    d.h(f"{selected} by combined headline and body length")
    bands = chosen("test_by_length")
    d.table(["Words", "Test reviews", "Accuracy", "Macro-F1", "MAE"],
            [[r.length_bin, f"{r.n:,}", fmt(r.accuracy), fmt(r.macro_f1), fmt(r.mae)]
             for r in bands.itertuples()])
    present = bands[bands.n.gt(0)]
    brow = present.loc[present.macro_f1.idxmax()]
    small = bands.loc[bands.n.lt(100), "length_bin"].tolist()
    other = present.drop(index=brow.name)
    comparison = (f" In the other groups it ranged from {other.macro_f1.min():.3f} "
                  f"to {other.macro_f1.max():.3f}." if len(other) else "")
    d.p(f"Macro-F1 peaked at {brow.macro_f1:.3f} for reviews with {brow.length_bin} words "
        f"(n = {int(brow.n):,})." + comparison + (" Groups under 100 reviews need caution. "
        if small else " ") + "A headline such as “Five Stars” could give away the label. "
        "A useful follow-up would mask explicit star counts and compare results by length.")
    denom = audit["test_with_product"]
    share = f"{audit['test_known_product']/denom:.1%}" if denom else "an unknown share"
    d.note(f"For test rows with product IDs, {share} involved products seen during training. "
           "The design measures performance for other customers in the same collection. "
           "A product-disjoint or forward-in-time test would answer a different generalization question.")

    d.page("09   /   Engineering", "Checks, reproducibility and conclusions")
    d.h("Can the text improve on a single guess?")
    interpretation = ("The results support using review language to distinguish the five ratings "
                      "for customers drawn from this collection." if b.ci_lower > 0 else
                      "This test does not establish a clear improvement from using review text.")
    d.p(interpretation + f" Relative to the dummy, the selected model changed accuracy by "
        f"{100*(test.accuracy-dummy.accuracy):+.1f} percentage points and mean absolute error by "
        f"{test.mae-dummy.mae:+.3f} stars. Category results are descriptive. A next step would be "
        "to test the same fixed model on later reviews and check whether the rating mix has shifted.")
    d.h("Software checks")
    d.p("Unit tests check parsing, preservation of “not good”, repeated review IDs, customer assignments, "
        "Athena result handling and fixed-label metrics. An integration test creates synthetic exports, "
        "fits the four models, verifies that a held-out token stays out of the vocabulary, and reconciles "
        "the test counts in every subgroup table. The fictional rows are kept separate from the experiment.")
    d.note(f"The local pytest run recorded {checks['passed']} passes, {checks['failed']} failures and "
           f"{checks['skipped']} skipped. The GitHub Actions workflow repeats the suite on pushes and "
           "pull requests. When published results are present, it also checks the test scores against "
           "the confusion matrices without accessing customer data.")
    d.h("Run record")
    details = meta["queries"]
    info = (f"The recorded queries scanned {sum(q['bytes_scanned'] for q in details)/1e9:,.2f} GB "
            f"in {sum(q['elapsed_ms'] for q in details)/1000:,.1f} seconds of total query execution time."
            if details else "The imported CSV files have no query timing or scan records.")
    d.p(f"Export recorded {meta['created_utc'][:10]} UTC in {meta['region']}. The source table was "
        f"{meta['database']}.{meta['table']}. " + info + f" Python {exp['python']}, scikit-learn "
        f"{exp['packages']['scikit-learn']}, LightGBM {exp['packages']['lightgbm']}, seed {exp['seed']}. "
        "The lockfile pins dependencies. The experiment log stores model settings and elapsed times.")
    d.p("These commands assume access to the original private Parquet table, a source-only checkout "
        "and a private results bucket in BUCKET. To rebuild the table from the four Kaggle files, "
        "follow the README and routes D and C in docs/athena.md.", 9.6)
    d.code("bash scripts/setup.sh\n" +
           'bash scripts/run_pipeline.sh --bucket "$BUCKET" ' + chr(92) + "\n" +
           f"  --database {meta['database']} --table {meta['table']} " + chr(92) + "\n" +
           f"  --modulus {modulus} --region {meta['region']}\n" +
           "bash scripts/finish.sh", 8.5)
    d.p("The data follow the Amazon US Customer Reviews schema on Kaggle (cynthiarempel). "
        "STAT 5293, Fall 2026, Lectures 11, 15, 18, 22–24 and the v2 project template. "
        "The repository README links the dataset and technical references.", 9.1, color=GRAY)

    d.page("Appendix   /   Athena SQL", "Parquet conversion and sampling")
    d.p(("The conversion below was run on the TSV source." if rebuild else
         "The source was already in Parquet. The first query documents the conversion path for rebuilding it.") +
        " Table names below are symbolic. The ingestion script substitutes the actual source, destination "
        "and sampling modulus before running each statement.", 10.1)
    sql = Path(__file__).resolve().parents[2] / "sql"
    for title, name in [("Partitioning by category", "00c_parquet"), ("Selecting eligible IDs", "05_sample")]:
        d.h(title)
        query = (sql / f"{name}.sql").read_text().replace("${table}", "reviews_parquet").replace(
            "${raw_table}", "reviews_tsv").replace("${modulus}", str(modulus))
        d.code("\n".join(line for line in query.splitlines() if not line.startswith("--")) + ";", 8.35)
    d.p("The sql directory also contains the raw table definition, all-category check, counts, "
        "approximate distinct estimates, rating and length summaries, and annual queries.", 9.3, color=GRAY)
    d.save(target)
    return intro + " " + strong + " " + decision + "\n\n" + contrast
