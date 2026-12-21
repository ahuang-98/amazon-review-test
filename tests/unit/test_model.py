"""Metric, split and freeze checks that use no Amazon data or AWS credentials."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

from amazon_review_sentiment import evaluate, predict, train


def test_metrics_keep_all_five_stars_and_regroup_only_after_prediction():
    actual = [1, 2, 3, 4, 5]
    result = train.scores(actual, [2, 1, 3, 5, 4])
    assert result["macro_f1"] == pytest.approx(0.2)
    assert result["mae"] == pytest.approx(0.8)
    assert result["grouped_3_macro_f1"] == pytest.approx(1.0)
    assert train.scores([5], [5])["macro_f1"] == pytest.approx(0.2)
    empty = train.scores([], [])
    assert empty["n"] == 0 and np.isnan(empty["macro_f1"])


def test_bootstrap_resamples_customers_not_individual_reviews():
    # With one customer, all five rows necessarily travel together in every draw.
    truth = np.array([1, 2, 3, 4, 5])
    candidate = np.array([1, 2, 3, 5, 5])
    dummy = np.full(5, 5)
    expected = train.scores(truth, candidate)["macro_f1"] - train.scores(truth, dummy)["macro_f1"]
    result = evaluate.paired_bootstrap(np.repeat("customer", 5), truth, candidate, dummy, "test", 50)
    assert result["n_customers"] == 1
    for key in ("ci_lower", "ci_upper", "delta_macro_f1"):
        assert result[key] == pytest.approx(expected)


def test_constant_class_prediction_and_probabilities():
    text = ["nice product", "poor quality", "nice product", "excellent value", "great value"]
    vectorizer = TfidfVectorizer().fit(text)
    model = DummyClassifier(strategy="most_frequent").fit(np.zeros((5, 1)), [5, 2, 5, 4, 4])
    bundle = {"selected": "Dummy", "models": {"Dummy": model}, "vectorizer": vectorizer, "svd": None}
    prediction = predict.predict(bundle, "unseen", "tokens")
    assert prediction["rating"] == 4  # Tie resolved by the smaller class index.
    assert sum(prediction["probabilities"].values()) == pytest.approx(1)
    with pytest.raises(ValueError, match="nonempty"):
        predict.predict(bundle, "", "   ")


def test_cross_partition_customer_rejected_before_model_fit(tmp_path):
    file = tmp_path / "prepared.csv"
    pd.DataFrame({"customer_id": ["011", "021", "011"], "product_category": ["Beauty"] * 3,
                  "star_rating": [5, 4, 3], "text": ["nice"] * 3, "words": [1] * 3,
                  "split": ["train", "validation", "test"]}).to_csv(file, index=False)
    with pytest.raises(ValueError, match="crosses partitions"):
        train.read_split(file, ["train"])


def test_changed_input_stops_evaluation_before_test_predictions(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "models").mkdir()
    prepared = tmp_path / "data/prepared.csv"
    prepared.write_text("original")
    joblib.dump({"prepared_sha256": train.checksum(prepared)}, tmp_path / "models/review_models.joblib")
    prepared.write_text("changed")
    with pytest.raises(ValueError, match="prepared.csv changed"):
        evaluate.run(tmp_path)
    assert not (tmp_path / "models/evaluation_started.json").exists()


def test_frozen_models_cannot_be_retrained(tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models/evaluation_started.json").write_text("{}")
    with pytest.raises(RuntimeError, match="already started"):
        train.run(tmp_path)
