"""Predict a new review using the local validation-selected model."""

import argparse
import json
from pathlib import Path

import joblib
from threadpoolctl import threadpool_limits

from .train import features_for


def predict(bundle, headline, body):
    text = " ".join((headline + " " + body).split())
    if not text:
        raise ValueError("Supply a nonempty headline or body.")
    name = bundle["selected"]
    model = bundle["models"][name]
    with threadpool_limits(limits=2):
        matrix = bundle["vectorizer"].transform([text])
        features = features_for(name, matrix, bundle["svd"])
        probabilities = model.predict_proba(features)[0]
    return {"model": name, "rating": int(model.classes_[probabilities.argmax()]),
            "probabilities": {str(k): float(p) for k, p in zip(model.classes_, probabilities)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headline", default="")
    parser.add_argument("--body", default="")
    args = parser.parse_args()
    # Use only a bundle you trained. Never load untrusted joblib files.
    bundle = joblib.load(Path("models/review_models.joblib"))
    try:
        result = predict(bundle, args.headline, args.body)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
