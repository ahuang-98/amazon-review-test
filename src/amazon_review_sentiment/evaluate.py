"""Score the frozen candidates on held-out customers and publish aggregates only."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from threadpoolctl import threadpool_limits

from .train import STARS, SEED, checksum, features_for, read_split, scores

NAVY, TEAL, AMBER = "#153354", "#00786e", "#c57826"
BINS = ("1-20", "21-50", "51-100", "101+")


def macro_from_counts(counts):
    """Vectorized five-class F1 for many small bootstrap replicates."""
    denom = counts.sum(axis=0) + counts.sum(axis=1)
    return np.divide(2 * counts.diagonal(), denom, out=np.zeros(5), where=denom > 0).mean()


def paired_bootstrap(customer, y, selected, dummy, model, replicates=500):
    """Draw customers with replacement, keeping paired predictions and all of their reviews."""
    codes, unique = pd.factorize(customer, sort=True)
    n = len(unique)
    # A cell index in the flattened 5 by 5 table for each review.
    cells = [(y - 1) * 5 + pred - 1 for pred in (selected, dummy)]

    def difference(weights):
        a, b = [np.bincount(c, weights=weights, minlength=25).reshape(5, 5) for c in cells]
        return macro_from_counts(a) - macro_from_counts(b)

    rng = np.random.default_rng(SEED)
    deltas = np.empty(replicates)
    for i in range(replicates):
        multiplicity = np.bincount(rng.integers(n, size=n), minlength=n)
        deltas[i] = difference(multiplicity[codes])
    low, high = np.quantile(deltas, [0.025, 0.975])
    return {"model": model, "reference": "Dummy", "n_customers": n,
            "replicates": replicates, "delta_macro_f1": difference(None),
            "ci_lower": low, "ci_upper": high}


def evaluate(bundle, test):
    """Return all aggregate tables. Use identical rows and label sets across models."""
    matrix = bundle["vectorizer"].transform(test.text)
    y = test.star_rating.to_numpy()
    lengths = pd.cut(test.words, [0, 20, 50, 100, np.inf], labels=BINS)
    categories = test.product_category
    results = {key: [] for key in ("test_overall", "test_by_category", "test_by_length",
                                   "test_by_star", "confusion")}
    predictions = {}
    for name, model in bundle["models"].items():
        start = perf_counter()
        pred = model.predict(features_for(name, matrix, bundle["svd"]))
        seconds = perf_counter() - start
        predictions[name] = pred
        results["test_overall"].append({"model": name, **scores(y, pred), "predict_seconds": seconds})
        for category in sorted(categories.unique()):
            mask = categories == category
            results["test_by_category"].append({"model": name, "product_category": category,
                                                 **scores(y[mask], pred[mask])})
        for band in BINS:
            mask = lengths == band
            results["test_by_length"].append({"model": name, "length_bin": band,
                                               **scores(y[mask], pred[mask])})
        p, r, f, support = precision_recall_fscore_support(y, pred, labels=STARS, zero_division=0)
        counts = confusion_matrix(y, pred, labels=STARS)
        for i, star in enumerate(STARS):
            results["test_by_star"].append({"model": name, "star_rating": star, "precision": p[i],
                                            "recall": r[i], "f1": f[i], "support": support[i]})
            for j, predicted in enumerate(STARS):
                share = counts[i, j] / support[i] if support[i] else np.nan
                results["confusion"].append({"model": name, "actual": star, "predicted": predicted,
                                             "n": counts[i, j], "row_share": share})
    winner = bundle["selected"]
    results["bootstrap"] = [paired_bootstrap(test.customer_id, y, predictions[winner],
                                             predictions["Dummy"], winner)]
    return {name: pd.DataFrame(records) for name, records in results.items()}


def style_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=.65, color="#d8e1e7")
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#b2c2cc")
    ax.tick_params(length=0, pad=6, colors=NAVY, labelsize=9)


def plot_categories(frame, destination):
    fig = Figure(figsize=(7, 3.1))
    ax = fig.subplots()
    fig.subplots_adjust(left=.105, right=.99, bottom=.25, top=.96)
    style_axis(ax)
    groups = frame.groupby("model", sort=False)
    palette = ["#8294a6", TEAL, NAVY, AMBER]
    for i, ((name, part), color) in enumerate(zip(groups, palette)):
        x = np.arange(len(part))
        ax.bar(x + (i - 1.5) * .19, part.macro_f1, width=.175, color=color, label=name)
    ax.set_xticks(x, part.product_category)
    ax.set_ylim(0, min(1.05, max(.1, 1.1 * frame.macro_f1.max())))
    ax.set_ylabel("Test macro-F1", color=NAVY, fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncol=4, fontsize=9, frameon=False)
    fig.savefig(destination, dpi=220)


def plot_confusion(frame, destination):
    fig = Figure(figsize=(7, 5.9), layout="constrained")
    axes = fig.subplots(2, 2)
    cmap = LinearSegmentedColormap.from_list("stars", ["#eff6f7", TEAL, NAVY])
    for i, (name, part) in enumerate(frame.groupby("model", sort=False)):
        ax = axes.flat[i]
        matrix = part.pivot(index="actual", columns="predicted", values="row_share").to_numpy()
        ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        for (row, col), share in np.ndenumerate(matrix):
            label = f"{share:.2f}" if np.isfinite(share) else "—"
            ax.text(col, row, label, ha="center", va="center", fontsize=8.2,
                    color="white" if share >= .38 else NAVY)
        ax.set_title(name, color=NAVY, fontsize=10.5, fontweight="bold")
        ax.set_xticks(range(5), STARS)
        ax.set_yticks(range(5), STARS)
        ax.tick_params(length=0, labelsize=8.5, colors=NAVY)
        ax.spines[:].set_visible(False)
        if i % 2 == 0:
            ax.set_ylabel("Actual stars", color=NAVY, fontsize=9)
        if i >= 2:
            ax.set_xlabel("Predicted stars", color=NAVY, fontsize=9)
    fig.savefig(destination, dpi=220)


def plot_curve(frame, destination):
    fig = Figure(figsize=(7, 2.4))
    ax = fig.subplots()
    fig.subplots_adjust(left=.13, right=.99, bottom=.23, top=.98)
    style_axis(ax)
    ax.plot(frame.n, frame.macro_f1, color=TEAL, marker="o", markersize=7, linewidth=1.8)
    ax.set_xticks(frame.n, [f"{n:,}" for n in frame.n])
    ax.set_ylabel("Validation macro-F1", color=NAVY, fontsize=9.5)
    ax.set_xlabel("Training reviews", color=NAVY, fontsize=9.5)
    lo, hi = frame.macro_f1.min(), frame.macro_f1.max()
    pad = max(.03, .45 * (hi - lo))
    ax.set_ylim(max(-.005, lo - pad), hi + pad)
    for row in frame.itertuples():
        ax.annotate(f"{row.macro_f1:.3f}", (row.n, row.macro_f1), xytext=(0, 9),
                    textcoords="offset points", fontsize=9, color=NAVY, ha="center")
    fig.savefig(destination, dpi=220)


def run(root: Path = Path(".")):
    models = root / "models"
    tables = root / "reports/tables"
    figures = root / "reports/figures"
    figures.mkdir(parents=True, exist_ok=True)
    if (tables / "test_overall.csv").exists() or (models / "evaluated.json").exists():
        raise RuntimeError("Test evaluation is complete. Read reports/tables/test_overall.csv.")
    prepared = root / "data/prepared.csv"
    model_file = models / "review_models.joblib"
    # Only load the private bundle produced by this project in this directory.
    bundle = joblib.load(model_file)
    for path, key in ((prepared, "prepared"), (tables / "validation.csv", "validation"),
                      (tables / "experiment.json", "experiment")):
        if checksum(path) != bundle[key + "_sha256"]:
            raise ValueError(f"{path.name} changed after training. Restore the original before evaluation.")
    frozen = json.dumps({"model_sha256": checksum(model_file), "selected": bundle["selected"]}) + "\n"
    started = models / "evaluation_started.json"
    if started.exists() and started.read_text() != frozen:
        raise RuntimeError("Restore the model bundle used to start evaluation.")
    started.write_text(frozen)
    test = read_split(prepared, ["test"])
    with threadpool_limits(limits=2):
        results = evaluate(bundle, test)

    # Publish the summary last. An interrupted run can resume with the same frozen models.
    with TemporaryDirectory(dir=models) as temp:
        stage = Path(temp)
        for name, frame in results.items():
            frame.to_csv(stage / f"{name}.csv", index=False)
        plot_categories(results["test_by_category"], stage / "category_scores.png")
        plot_confusion(results["confusion"], stage / "confusion_matrices.png")
        plot_curve(pd.read_csv(tables / "learning_curve.csv"), stage / "learning_curve.png")
        for path in stage.iterdir():
            if path.name != "test_overall.csv":
                path.replace((figures if path.suffix == ".png" else tables) / path.name)
        (stage / "test_overall.csv").replace(tables / "test_overall.csv")
    (models / "evaluated.json").write_text(frozen)
    print(results["test_overall"].to_string(index=False))
    return results["test_overall"]


if __name__ == "__main__":
    run()
