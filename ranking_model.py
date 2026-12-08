
import pickle
import pandas as pd
from xgboost import XGBRanker

FEATURE_COLUMNS = [
    "semantic_score",
    "rating_normalized",
    "popularity_normalized",
    "budget_match",
    "state_match",
    "type_match"
]


def prepare_features(data):

    missing = [
        col for col in FEATURE_COLUMNS
        if col not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing features: {missing}")

    features = data[FEATURE_COLUMNS].copy()

    for col in FEATURE_COLUMNS:
        features[col] = pd.to_numeric(
            features[col], errors="coerce"
        ).fillna(0)

    return features


def train_ranker(training_data, model_path="xgb_ranker.pkl"):

    required = ["query_id", "relevance"] + FEATURE_COLUMNS

    missing = [
        col for col in required
        if col not in training_data.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data = training_data.copy()

    data["relevance"] = pd.to_numeric(
        data["relevance"], errors="coerce"
    )

    data = data.dropna(subset=["query_id", "relevance"])
    data["relevance"] = data["relevance"].astype(int)

    if (data["relevance"] < 0).any():
        raise ValueError("Relevance labels cannot be negative.")

    data = data.sort_values("query_id").reset_index(drop=True)

    group_sizes = (
        data.groupby("query_id", sort=False)
        .size()
        .tolist()
    )

    if len(group_sizes) < 2:
        raise ValueError("At least two query groups are required.")

    if not data.groupby("query_id")["relevance"].nunique().ge(2).any():
        raise ValueError(
            "Training data must contain relevance differences."
        )

    X = prepare_features(data)
    y = data["relevance"]

    ranker = XGBRanker(
        objective="rank:pairwise",
        eval_metric="ndcg",
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )

    ranker.fit(
        X,
        y,
        group=group_sizes,
        verbose=False
    )

    with open(model_path, "wb") as file:
        pickle.dump(ranker, file)

    return ranker


def load_ranker(model_path="xgb_ranker.pkl"):

    with open(model_path, "rb") as file:
        return pickle.load(file)


def rerank_candidates(candidates, ranker):

    result = candidates.copy()

    features = prepare_features(result)

    result["xgb_rank_score"] = ranker.predict(features)

    return result.sort_values(
        "xgb_rank_score",
        ascending=False
    ).reset_index(drop=True)
