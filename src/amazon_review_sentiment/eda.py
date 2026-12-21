"""Reconcile full-population Athena aggregates before analyzing the sample."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

CATEGORY = "product_category"
COLORS = {"Apparel": "#153354", "Beauty": "#00786e", "Electronics": "#c57826", "Sports": "#905786"}
TEXT = ["missing_headlines", "missing_bodies", "missing_text"]
MISSING = [*TEXT, "missing_customer_ids", "missing_product_ids", "missing_review_ids",
           "invalid_ratings", "missing_dates"]
LENGTH = ["mean_body_words", "median_body_words", "p90_body_words"]
COUNTS = ["nonblank_review_ids", "unique_review_ids", "duplicate_review_rows",
          "unique_customers", "approx_customers", "unique_products", "approx_products",
          *MISSING, "eligible_reviews"]


def _check(condition, message):
    if not np.all(condition):
        raise ValueError(message)


def _read(data, name, columns=(), key=None):
    """Keep only aggregate fields, even when a user adds columns to the export."""
    fields = [CATEGORY, "n_reviews", *columns]
    keys = [CATEGORY] if key is None else [CATEGORY, key]
    df = pd.read_csv(data / f"{name}.csv", usecols=fields).sort_values(keys)
    _check(set(df[CATEGORY]) == set(COLORS), f"{name}.csv must cover exactly four categories")
    _check(not df.duplicated(keys).any(), f"Duplicate groups in {name}.csv")
    for col in fields[1:]:
        x = pd.to_numeric(df[col], errors="raise")
        if col in [*LENGTH, "mean_rating"]:
            _check(np.isfinite(x.dropna()), f"Invalid {col} in {name}.csv")
            df[col] = x
        else:
            _check((x >= 0) & (x % 1 == 0), f"Invalid {col} in {name}.csv")
            df[col] = x.astype("int64")
    _check(df.n_reviews > 0, f"Empty groups in {name}.csv")
    return df


def _validate_counts(counts, check):
    total = counts.n_reviews
    _check(check.n_reviews == total, "Category sizes differ between check.csv and counts.csv")
    _check(counts[MISSING].le(total, axis=0), "Missing counts exceed category size")
    _check(counts.nonblank_review_ids + counts.missing_review_ids == total, "Review ID mismatch")
    _check(counts.unique_review_ids + counts.duplicate_review_rows == counts.nonblank_review_ids,
           "Duplicate review count mismatch")
    _check(counts.unique_customers <= total - counts.missing_customer_ids, "Customer count mismatch")
    _check(counts.unique_products <= total - counts.missing_product_ids, "Product count mismatch")
    # An ineligible row can simultaneously lack an ID, a valid rating and text.
    issues = counts[["missing_review_ids", "missing_customer_ids", "invalid_ratings", "missing_text"]]
    _check((total - counts.eligible_reviews).between(issues.max(axis=1), issues.sum(axis=1)),
           "Eligibility totals do not agree with missing fields")
    _check(counts.eligible_reviews > 0, "Each category needs eligible reviews")


def _ratings(counts, rating):
    _check(rating.star_rating.between(0, 5), "Use 0 for invalid ratings in eda.csv")
    _check(rating[TEXT].le(rating.n_reviews, axis=0), "Missing text counts exceed group size")
    _check(rating.missing_text.between(
        rating.missing_headlines + rating.missing_bodies - rating.n_reviews,
        rating[TEXT[:2]].min(axis=1)), "Missing text totals disagree")
    grouped = rating.groupby(CATEGORY)
    for col in ["n_reviews", *TEXT]:
        _check(grouped[col].sum() == counts[col], f"Rating groups disagree with counts.csv on {col}")
    valid = rating.star_rating > 0
    counts["valid_ratings"] = counts.n_reviews - counts.invalid_ratings
    _check(rating[valid].groupby(CATEGORY).n_reviews.sum().reindex(counts.index, fill_value=0)
           == counts.valid_ratings, "Invalid rating totals disagree")
    stars = (rating.star_rating * rating.n_reviews).groupby(rating[CATEGORY]).sum()
    counts["mean_rating"] = stars / counts.valid_ratings
    fives = rating[rating.star_rating == 5].set_index(CATEGORY).n_reviews
    counts["five_star_share"] = fives.reindex(counts.index, fill_value=0) / counts.valid_ratings
    rating["rating_share"] = rating.n_reviews.where(valid) / rating[CATEGORY].map(counts.valid_ratings)
    rating["nonblank_bodies"] = rating.n_reviews - rating.missing_bodies
    present = rating.nonblank_bodies > 0
    _check(rating.loc[present, LENGTH] >= 1, "Missing or invalid body lengths")
    _check(rating.loc[~present, LENGTH].isna(), "Unexpected lengths for empty bodies")
    words = rating.mean_body_words * rating.nonblank_bodies
    counts["mean_body_words"] = (words.groupby(rating[CATEGORY]).sum()
                                 / grouped.nonblank_bodies.sum().replace(0, np.nan))
    return fives.reindex(counts.index, fill_value=0)


def _yearly(counts, yearly, fives):
    _check(yearly.review_year.between(0, 9999), "Invalid review year")
    _check(yearly.valid_ratings <= yearly.n_reviews, "Too many valid ratings in yearly.csv")
    _check(yearly.five_star_reviews <= yearly.valid_ratings, "Too many five-star ratings in yearly.csv")
    valid = yearly.valid_ratings > 0
    _check(yearly.loc[valid, "mean_rating"].between(1, 5), "Invalid annual mean rating")
    yearly["five_star_share"] = yearly.five_star_reviews / yearly.valid_ratings.where(valid)
    grouped = yearly.groupby(CATEGORY)
    for col in ["n_reviews", "valid_ratings"]:
        _check(grouped[col].sum() == counts[col], f"Annual totals disagree on {col}")
    _check(grouped.five_star_reviews.sum() == fives, "Annual five-star totals disagree")
    undated = yearly[yearly.review_year == 0].set_index(CATEGORY).n_reviews
    _check(undated.reindex(counts.index, fill_value=0) == counts.missing_dates,
           "Missing date totals disagree")


def summarize(data: Path) -> dict[str, pd.DataFrame]:
    check = _read(data, "check").set_index(CATEGORY)
    counts = _read(data, "counts", COUNTS).set_index(CATEGORY)
    rating = _read(data, "eda", ["star_rating", *TEXT, *LENGTH], "star_rating")
    yearly = _read(data, "yearly", ["review_year", "valid_ratings", "mean_rating",
                                    "five_star_reviews"], "review_year")
    _validate_counts(counts, check)
    fives = _ratings(counts, rating)
    _yearly(counts, yearly, fives)
    for entity in ["customer", "product"]:
        exact = counts[f"unique_{entity}s"]
        approx = counts[f"approx_{entity}s"]
        counts[f"{entity}_relative_error"] = (approx - exact) / exact.replace(0, np.nan)
    missing = counts.reset_index().melt(id_vars=[CATEGORY], value_vars=MISSING,
                                        var_name="field", value_name="n_missing")
    missing["share"] = missing.n_missing / missing[CATEGORY].map(counts.n_reviews)
    return {"counts": counts.reset_index(), "rating_distribution": rating,
            "yearly": yearly, "missingness": missing}


def _panel(left_title, right_title):
    fig = Figure(figsize=(9, 4))
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(top=.76, bottom=.16, left=.07, right=.98, wspace=.27)
    for ax, title in zip(axes, (left_title, right_title)):
        ax.set_title(title, loc="left", fontsize=12, weight="bold", color="#153354", pad=10)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b9c6d2")
        ax.grid(axis="y", color="#e4eaf0")
        ax.set_axisbelow(True)
        ax.tick_params(colors="#365069", length=0, pad=5, labelsize=10)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    return fig, axes


def _save(fig, path):
    fig.legend(loc="upper center", ncol=4, frameon=False, fontsize=11, columnspacing=1.5)
    fig.savefig(path, dpi=225)


def _figures(rating, yearly, output):
    fig, (mix, length) = _panel("Share of valid ratings", "Median words per nonblank body")
    stars = np.arange(1, 6)
    for i, (category, color) in enumerate(COLORS.items()):
        r = rating[rating[CATEGORY] == category].set_index("star_rating").reindex(stars)
        mix.bar(stars + (i - 1.5) * .2, r.rating_share.fillna(0) * 100, width=.19, color=color)
        length.plot(stars, r.median_body_words, color=color, label=category,
                    marker="os^D"[i], markersize=5, linewidth=2)
    mix.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    for ax in (mix, length):
        ax.set_xticks(stars)
        ax.set_xlabel("Star rating", color="#365069", labelpad=5)
        ax.set_ylim(bottom=0)
    if not rating.loc[rating.star_rating > 0, "nonblank_bodies"].sum():
        length.text(.5, .5, "No nonblank bodies", ha="center", transform=length.transAxes)
        length.set_axis_off()
    _save(fig, output / "rating_and_length.png")

    fig, (volume, share) = _panel("Reviews by year", "Five-star share of valid ratings")
    dated = yearly[yearly.review_year > 0]
    for i, (category, color) in enumerate(COLORS.items()):
        group = dated[dated[CATEGORY] == category].set_index("review_year")
        if len(group):
            group = group.reindex(range(group.index.min(), group.index.max() + 1))
        line = dict(marker="os^D"[i], markersize=4, linewidth=1.8, color=color)
        volume.plot(group.index, group.n_reviews, label=category, **line)
        share.plot(group.index, group.five_star_share * 100, **line)
    if dated.empty:
        for ax in (volume, share):
            ax.text(.5, .5, "No dated reviews", ha="center", transform=ax.transAxes)
            ax.set_axis_off()
    else:
        first, last = dated.review_year.min(), dated.review_year.max()
        ticks = np.linspace(first, last, min(5, last - first + 1)).round().astype(int)
        for ax in (volume, share):
            ax.set_ylim(bottom=0)
            if first == last:
                ax.set_xlim(first - .5, first + .5)
            ax.set_xticks(ticks, ticks.astype(str))
        if dated.n_reviews.max() >= 10_000:
            volume.yaxis.set_major_formatter(lambda x, _: f"{x / 1e6:g}M" if x >= 1e6
                                             else f"{x / 1e3:g}k" if x else "0")
        if dated.valid_ratings.sum() == 0:
            share.text(.5, .5, "No dated valid ratings", ha="center", transform=share.transAxes)
            share.set_axis_off()
        elif dated.five_star_reviews.sum() == 0:
            share.set_ylim(0, 100)
        share.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    _save(fig, output / "yearly.png")


def run(root: Path) -> None:
    summaries = summarize(root / "data")
    tables, figures = (root / "reports" / sub for sub in ("tables", "figures"))
    for folder in (tables, figures):
        folder.mkdir(parents=True, exist_ok=True)
    for name, summary in summaries.items():
        summary.to_csv(tables / f"{name}.csv", index=False)
    _figures(summaries["rating_distribution"], summaries["yearly"], figures)
    print(summaries["counts"][[CATEGORY, "n_reviews", "eligible_reviews", "five_star_share"]]
          .to_string(index=False))


if __name__ == "__main__":
    run(Path.cwd())
