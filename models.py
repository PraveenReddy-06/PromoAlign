"""Fit two point-in-time demand models and evaluate the same held-out cohorts."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from config import DATA, SEED
from preprocess import add_offer_features, read

CATEGORICAL = ["store_id", "product_id", "segment", "category"]
BASE_FEATURES = ["discount", "bundle", "points", "season_sin", "season_cos", "festival", "lag12"]
RECENT_FEATURES = ["lag4", "web_signal", "affinity"]
TRAIN_END = 77
VALIDATION_END = 90


def build_model(recent):
    numeric = BASE_FEATURES + (RECENT_FEATURES if recent else [])
    transform = ColumnTransformer([
        ("numeric", "passthrough", numeric),
        ("categories", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), CATEGORICAL),
    ]).set_output(transform="pandas")
    return make_pipeline(transform, HistGradientBoostingRegressor(
        loss="poisson", learning_rate=.09, max_iter=135, max_leaf_nodes=25,
        min_samples_leaf=20, l2_regularization=.35, early_stopping=False,
        monotonic_cst={"numeric__discount": 1}, random_state=SEED,
    ))


def split_cohorts(panel):
    observed = panel.loc[~panel.stockout & panel.audience.gt(0)].copy()
    return tuple(observed.loc[mask] for mask in (
        observed.week.le(TRAIN_END), observed.week.between(TRAIN_END + 1, VALIDATION_END),
        observed.week.gt(VALIDATION_END),
    ))


def score(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    errors = np.abs(actual - predicted)
    return {"mae": round(float(errors.mean()), 4) if len(actual) else None,
            "wape": round(float(errors.sum() / actual.sum()), 5) if actual.sum() else None,
            "rows": len(actual)}


def train(path=DATA):
    panel = read(path, "panel")
    train_rows, validation, test = split_cohorts(panel)
    if train_rows.empty or test.empty:
        raise ValueError("The observed panel must include uncensored training and held-out weeks.")
    bundle = {}
    points = {"test_weeks": [int(test.week.min()), int(test.week.max())],
              "validation_weeks": [int(validation.week.min()), int(validation.week.max())],
              "train_rows": len(train_rows), "excluded_stockout_rows": int(panel.stockout.sum())}
    predictions = {
        "last_4_weeks": test.lag4.fillna(train_rows.units.sum() / train_rows.audience.sum()) * test.audience,
    }
    with threadpool_limits(limits=2):
        for name, recent in [("adaptive", True), ("history_only", False)]:
            estimator = build_model(recent)
            estimator.fit(train_rows, train_rows.rate,
                          histgradientboostingregressor__sample_weight=train_rows.audience)
            predictions[name] = estimator.predict(test) * test.audience
            bundle[name] = estimator
        # Permute only the fields actually used by the model, on held-out rows.
        inputs = CATEGORICAL + BASE_FEATURES + RECENT_FEATURES
        sample = test.sample(min(len(test), 1800), random_state=SEED)
        ranks = permutation_importance(bundle["adaptive"], sample[inputs], sample.rate,
                                       scoring="neg_mean_absolute_error", n_repeats=2,
                                       sample_weight=sample.audience, random_state=SEED)
    points["scores"] = {
        name: {
            "overall": score(test.units, estimate),
            "regional_spikes": score(test.units[test.regional_spike.eq(1)], np.asarray(estimate)[test.regional_spike.eq(1)]),
        } for name, estimate in predictions.items()
    }
    points["importance"] = sorted(
        [{"feature": field, "weight": round(float(weight), 6)} for field, weight in zip(inputs, ranks.importances_mean)],
        key=lambda item: item["weight"], reverse=True,
    )
    products = read(path / "raw", "products")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    vectors = vectorizer.fit_transform(products.description)
    bundle.update({"vectorizer": vectorizer, "vectors": vectors, "product_ids": products.product_id.to_list()})
    joblib.dump(bundle, path / "models.joblib")
    (path / "quality.json").write_text(json.dumps(points, indent=2), encoding="utf-8")
    print(json.dumps(points["scores"], indent=2))
    return points


def predict(bundle, feature_rows, offer, mode="adaptive"):
    features = add_offer_features(feature_rows.assign(offer=offer))
    with threadpool_limits(limits=2):
        return bundle[mode].predict(features)


def substitutes(bundle, product_id, description=None, limit=3):
    ids = bundle["product_ids"]
    vectors = bundle["vectors"]
    query = bundle["vectorizer"].transform([description]) if description else vectors[ids.index(product_id)]
    similarity = (vectors @ query.T).toarray().ravel()
    ranked = np.argsort(-similarity, kind="stable")
    return [ids[index] for index in ranked if ids[index] != product_id and similarity[index] > 0][:limit]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=DATA)
    train(parser.parse_args().path)


def retrain_candidate(path, campaigns):
    """Save a future candidate. Keep the historical backtest and launch model fixed."""
    observations = [
        {**row["source"], "offer": row["offer"], "audience": row["audience"], "units": row["units"]}
        for campaign in campaigns if campaign["status"] == "Simulated"
        for row in campaign["result"]["rows"] if not row["stockout"]
    ]
    if not observations:
        raise ValueError("Run a campaign with at least one uncensored follow-up week before retraining.")
    updated = add_offer_features(pd.DataFrame(observations))
    updated["rate"] = updated.units / updated.audience
    initial = read(path, "panel").query("not stockout")
    training = pd.concat([initial, updated], ignore_index=True)
    estimator = build_model(True)
    with threadpool_limits(limits=2):
        estimator.fit(training, training.rate, histgradientboostingregressor__sample_weight=training.audience)
    metadata = {"new_cohorts": len(updated), "training_rows": len(training),
                "trained_through_week": int(training.week.max())}
    joblib.dump({"model": estimator, "metadata": metadata}, path / "learning_candidate.joblib")
    (path / "learning_candidate.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
