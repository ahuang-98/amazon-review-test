"""Fit pooled text classifiers and select one using validation macro-F1."""

from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import joblib
import yaml
from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from threadpoolctl import threadpool_limits

CONFIG = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs/config.yaml").read_text())
SEED = CONFIG["seed"]
STARS = np.arange(1, 6)
MODEL_PARAMS = CONFIG["models"]
MODEL_PARAMS["LightGBM"]["random_state"] = SEED
TFIDF = CONFIG["tfidf"]
TFIDF["ngram_range"] = tuple(TFIDF["ngram_range"])


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scores(y, predicted):
    """Use fixed label sets even in categories missing a star level."""
    y, predicted = np.asarray(y), np.asarray(predicted)
    if len(y) == 0:
        return dict(n=0, accuracy=np.nan, macro_f1=np.nan, weighted_f1=np.nan,
                    mae=np.nan, grouped_3_macro_f1=np.nan)
    # The three sentiment bands are a diagnostic for the same predictions.
    groups = np.array([0, 0, 1, 2, 2])
    return {
        "n": len(y),
        "accuracy": np.mean(y == predicted),
        "macro_f1": f1_score(y, predicted, labels=STARS, average="macro", zero_division=0),
        "weighted_f1": f1_score(y, predicted, labels=STARS, average="weighted", zero_division=0),
        "mae": np.mean(np.abs(y.astype(int) - predicted.astype(int))),
        "grouped_3_macro_f1": f1_score(groups[y - 1], groups[predicted - 1],
                                     labels=[0, 1, 2], average="macro", zero_division=0),
    }


def read_split(path, splits):
    """Read only required columns. Never feed identifiers or category to the vectorizer."""
    frame = pd.read_csv(path, usecols=["customer_id", "product_category", "star_rating",
                                       "text", "words", "split"], keep_default_na=False,
                        dtype={"customer_id": str, "text": str, "star_rating": int, "words": int})
    if set(frame.split) != {"train", "validation", "test"}:
        raise ValueError("Expected train, validation and test partitions.")
    if (frame.customer_id.str.strip() == "").any() or (frame.groupby("customer_id").split.nunique() > 1).any():
        raise ValueError("A customer is missing or crosses partitions.")
    result = frame.loc[frame.split.isin(splits)].reset_index(drop=True)
    if not result.star_rating.isin(STARS).all() or (result.words < 1).any():
        raise ValueError("Invalid star or empty text in prepared data.")
    return result


def learning_curve(train, validation):
    """Use nested stratified subsets. Each point learns a fresh vocabulary and IDF."""
    rng = np.random.default_rng(SEED)
    by_star = [rng.permutation(group.index) for _, group in train.groupby("star_rating")]
    for fraction in (0.25, 0.5):
        rows = np.concatenate([indices[:max(1, round(fraction * len(indices)))] for indices in by_star])
        part = train.loc[rows]
        vocabulary = TfidfVectorizer(**TFIDF)
        features = vocabulary.fit_transform(part.text)
        model = LogisticRegression(**MODEL_PARAMS["Logistic regression"])
        model.fit(features, part.star_rating)
        predicted = model.predict(vocabulary.transform(validation.text))
        yield {"fraction": fraction, "n": len(part),
               "macro_f1": scores(validation.star_rating, predicted)["macro_f1"]}


def features_for(name, matrix, svd):
    if name == "Dummy":
        return np.zeros((matrix.shape[0], 1))
    if name == "LightGBM":
        return pd.DataFrame(svd.transform(matrix))
    return matrix


def run(root: Path = Path(".")) -> str:
    """Train on train only. Store the shared vocabulary once and keep it private."""
    models = root / "models"
    tables = root / "reports/tables"
    for directory in (models, tables):
        directory.mkdir(parents=True, exist_ok=True)
    if (models / "evaluation_started.json").exists() or (tables / "test_overall.csv").exists():
        raise RuntimeError("Test evaluation already started. Use the saved comparison.")
    path = root / "data/prepared.csv"
    digest = checksum(path)
    dev = read_split(path, ["train", "validation"])
    train = dev[dev.split == "train"]
    validation = dev[dev.split == "validation"]
    if set(train.star_rating) != set(STARS):
        raise ValueError("All five ratings must occur in training. Increase the sample size.")
    print(f"Training on {len(train):,} reviews. Validation has {len(validation):,} reviews.", flush=True)
    classifiers = {
        "Dummy": DummyClassifier(**MODEL_PARAMS["Dummy"]),
        "Naive Bayes": MultinomialNB(**MODEL_PARAMS["Naive Bayes"]),
        "Logistic regression": LogisticRegression(**MODEL_PARAMS["Logistic regression"]),
        "LightGBM": LGBMClassifier(**MODEL_PARAMS["LightGBM"]),
    }
    records = []
    with threadpool_limits(limits=2):
        curve = list(learning_curve(train, validation))
        start = perf_counter()
        vocabulary = TfidfVectorizer(**TFIDF)
        xtrain = vocabulary.fit_transform(train.text)
        xval = vocabulary.transform(validation.text)
        vectorizer_seconds = perf_counter() - start
        if xtrain.shape[1] < 2:
            raise ValueError("Need two or more distinct terms in the training vocabulary.")
        components = min(32, *xtrain.shape)
        svd = TruncatedSVD(n_components=components, n_iter=5, random_state=SEED)
        for name, model in classifiers.items():
            print(f"Fitting {name}", flush=True)
            start = perf_counter()
            if name == "LightGBM":
                features = pd.DataFrame(svd.fit_transform(xtrain))
            else:
                features = features_for(name, xtrain, svd)
            model.fit(features, train.star_rating)
            fitted = perf_counter()
            predicted = model.predict(features_for(name, xval, svd))
            elapsed = perf_counter() - fitted
            result = scores(validation.star_rating, predicted)
            records.append({"model": name, **result, "fit_seconds": fitted - start,
                            "predict_seconds": elapsed,
                            "n_features": features.shape[1] if name != "Dummy" else 0})
            if name == "Logistic regression":
                curve.append({"fraction": 1.0, "n": len(train), "macro_f1": result["macro_f1"]})

    # Resolve an exact tie in favor of the first, simpler pipeline.
    selected = max(records, key=lambda row: row["macro_f1"])["model"]
    validation_table = pd.DataFrame(records)
    validation_table["selected"] = validation_table.model == selected
    experiment = {
        "selected": selected, "seed": SEED, "vocabulary_size": xtrain.shape[1],
        "svd_components": components, "vectorizer_seconds": vectorizer_seconds,
        "models": MODEL_PARAMS, "tfidf": TFIDF, "python": platform.python_version(),
        "packages": {p: version(p) for p in ("numpy", "scipy", "pandas", "scikit-learn",
                                             "lightgbm", "joblib", "matplotlib")},
        "created_utc": datetime.now(timezone.utc).isoformat(), "prepared_sha256": digest,
    }
    validation_table.to_csv(tables / "validation.csv", index=False)
    pd.DataFrame(curve).to_csv(tables / "learning_curve.csv", index=False)
    (tables / "experiment.json").write_text(json.dumps(experiment, indent=2) + "\n")
    bundle = {"selected": selected, "vectorizer": vocabulary, "svd": svd, "models": classifiers,
              "prepared_sha256": digest, "validation_sha256": checksum(tables / "validation.csv"),
              "experiment_sha256": checksum(tables / "experiment.json")}
    temp = models / "review_models.tmp"
    joblib.dump(bundle, temp, compress=3)
    temp.replace(models / "review_models.joblib")
    print(validation_table[["model", "accuracy", "macro_f1", "mae", "selected"]].to_string(index=False))
    print("Selected by validation macro-F1:", selected)
    return selected


if __name__ == "__main__":
    run()
