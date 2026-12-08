
import os
import numpy as np
import pandas as pd
import streamlit as st

from sentence_transformers import SentenceTransformer
from ranking_model import load_ranker, rerank_candidates

DATA_PATH = "holiday_destination_india_cleaned.csv"
MODEL_NAME = "all-MiniLM-L6-v2"
RANKER_PATH = "xgb_ranker.pkl"


def clean_dataset(df):
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "", regex=False)
    )

    required = [
        "destinationname",
        "state",
        "type",
        "budget",
        "rating"
    ]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing dataset columns: {missing}")

    for col in ["destinationname", "state", "type", "budget"]:
        df[col] = df[col].fillna("").astype(str).str.strip()

    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(0)

    if "popularityscore" not in df.columns:
        df["popularityscore"] = 0

    df["popularityscore"] = pd.to_numeric(
        df["popularityscore"], errors="coerce"
    ).fillna(0)

    if "averagecost" in df.columns:
        df["averagecost"] = pd.to_numeric(
            df["averagecost"], errors="coerce"
        )

    df = df[df["destinationname"] != ""].copy()
    df = df.drop_duplicates(
        subset=["destinationname", "state", "type", "budget"]
    ).reset_index(drop=True)

    return df


def min_max_scale(series):
    series = pd.to_numeric(series, errors="coerce").fillna(0)

    min_val = series.min()
    max_val = series.max()

    if max_val == min_val:
        return pd.Series(0.5, index=series.index)

    return (series - min_val) / (max_val - min_val)


def create_destination_text(df):
    columns = [
        "destinationname",
        "state",
        "type",
        "budget"
    ]

    if "besttimetovisit" in df.columns:
        columns.append("besttimetovisit")

    return (
        df[columns]
        .fillna("")
        .astype(str)
        .agg(" ".join, axis=1)
        .tolist()
    )


@st.cache_resource
def load_ml_resources():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    print("Loading destination dataset...")

    data = pd.read_csv(DATA_PATH)
    data = clean_dataset(data)

    print("Loading Sentence Transformer...")

    model = SentenceTransformer(MODEL_NAME)

    destination_text = create_destination_text(data)

    embeddings = model.encode(
        destination_text,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    data["rating_normalized"] = min_max_scale(data["rating"])

    data["popularity_normalized"] = min_max_scale(
        data["popularityscore"]
    )

    ranker = None

    if os.path.exists(RANKER_PATH):
        try:
            ranker = load_ranker(RANKER_PATH)
            print("XGBoost ranker loaded successfully.")
        except Exception as error:
            print(f"Could not load XGBoost ranker: {error}")
    else:
        print("XGBoost model not found. Using fallback ranking.")

    return data, model, embeddings, ranker


df, embed_model, destination_embeddings, ranker = load_ml_resources()




def extract_budget(query, data):
    query = query.lower()

    budget_values = data["budget"].dropna().unique()

    for value in budget_values:
        if str(value).lower() in query:
            return value

    if any(word in query for word in [
        "cheap", "low budget", "affordable",
        "budget-friendly", "budget friendly",
        "economical", "inexpensive"
    ]):
        target = "low"

    elif any(word in query for word in [
        "luxury", "expensive", "high budget",
        "premium"
    ]):
        target = "high"

    elif any(word in query for word in [
        "moderate", "medium budget", "mid-range"
    ]):
        target = "medium"

    else:
        return None

    for value in budget_values:
        if str(value).strip().lower() == target:
            return value

    return None



def extract_state(query, data):
    query = query.lower()

    for state in data["state"].dropna().unique():
        if state.lower() in query:
            return state

    return None



def extract_travel_type(query, data):
    query = query.lower()

    travel_types = data["type"].dropna().unique()

    for value in travel_types:
        if str(value).lower() in query:
            return value

    category_aliases = {
        "Mountain": [
            "hill station", "hill stations",
            "mountain", "mountains", "hills"
        ],
        "Nature": [
            "nature", "natural getaway", "nature retreat"
        ],
        "Beach": [
            "beach", "beaches", "coastal"
        ],
        "Adventure": [
            "adventure", "trekking", "hiking"
        ],
        "Wildlife": [
            "wildlife", "safari", "national park"
        ],
        "Historical": [
            "historical", "heritage", "forts"
        ],
        "Religious": [
            "religious", "spiritual", "pilgrimage"
        ],
        "Cultural": [
            "cultural", "culture"
        ],
        "City": [
            "city", "urban"
        ],
        "Luxury": [
            "luxury", "luxurious"
        ]
    }

    for category, keywords in category_aliases.items():
        if any(keyword in query for keyword in keywords):
            for value in travel_types:
                if str(value).strip().lower() == category.lower():
                    return value

    return None



def get_recommendations(user_query, top_n=5):
    if not user_query or not user_query.strip():
        return pd.DataFrame()

    query = user_query.strip()

    query_embedding = embed_model.encode(
        [query],
        normalize_embeddings=True
    )[0]

    semantic_scores = destination_embeddings @ query_embedding

    candidates = df.copy()
    candidates["semantic_score"] = semantic_scores

    budget = extract_budget(query, candidates)
    state = extract_state(query, candidates)
    travel_type = extract_travel_type(query, candidates)

    candidates["budget_match"] = 0
    candidates["state_match"] = 0
    candidates["type_match"] = 0

    if budget:
        candidates["budget_match"] = (
            candidates["budget"].str.lower() == budget.lower()
        ).astype(int)

    if state:
        candidates["state_match"] = (
            candidates["state"].str.lower() == state.lower()
        ).astype(int)

    if travel_type:
        candidates["type_match"] = (
            candidates["type"].str.lower() == travel_type.lower()
        ).astype(int)

    # Keep the requested state whenever matching records exist
    if state:
        state_candidates = candidates[
            candidates["state_match"] == 1
        ]

        if not state_candidates.empty:
            candidates = state_candidates.copy()

    # Count how many explicit preferences each destination matches
    active_preferences = []

    if state:
        active_preferences.append("state_match")

    if travel_type:
        active_preferences.append("type_match")

    if budget:
        active_preferences.append("budget_match")

    if active_preferences:
        candidates["preference_match_count"] = (
            candidates[active_preferences].sum(axis=1)
        )

        candidates["preference_score"] = (
            candidates["preference_match_count"]
            / len(active_preferences)
        )
    else:
        candidates["preference_score"] = 0

    # XGBoost ranking
    if ranker is not None:
        try:
            candidates = rerank_candidates(candidates, ranker)

            candidates["xgb_normalized"] = min_max_scale(
                candidates["xgb_rank_score"]
            )

        except Exception as error:
            print(f"XGBoost ranking failed: {error}")
            candidates["xgb_normalized"] = min_max_scale(
                candidates["semantic_score"]
            )
    else:
        candidates["xgb_normalized"] = min_max_scale(
            candidates["semantic_score"]
        )

    # Combine preference matching and model ranking
    candidates["match_score"] = (
        candidates["preference_score"] * 70
        + candidates["xgb_normalized"] * 30
    )

    candidates = candidates.sort_values(
        by=["preference_score", "match_score"],
        ascending=[False, False]
    )

    candidates["similarity_score"] = candidates["semantic_score"]

    def build_reason(row):
        reasons = []

        if row["semantic_score"] >= 0.45:
            reasons.append("Strong semantic match")

        if row["budget_match"]:
            reasons.append("Matches your budget preference")

        if row["state_match"]:
            reasons.append("Located in your preferred state")

        if row["type_match"]:
            reasons.append("Matches your preferred travel category")

        if row["rating"] >= 4:
            reasons.append("Highly rated destination")

        if not reasons:
            reasons.append("Recommended based on overall ranking")

        return " • ".join(reasons)

    candidates["reason"] = candidates.apply(
        build_reason,
        axis=1
    )

    candidates = candidates.drop_duplicates(
        subset=["destinationname"]
    )

    return candidates.head(top_n).reset_index(drop=True)
