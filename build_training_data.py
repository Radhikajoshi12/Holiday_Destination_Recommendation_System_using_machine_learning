
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

DATA_PATH = "holiday_destination_india_cleaned.csv"
OUTPUT_PATH = "training_data.csv"
MODEL_NAME = "all-MiniLM-L6-v2"


def normalize(values):
    values = pd.to_numeric(values, errors="coerce").fillna(0)
    min_val = values.min()
    max_val = values.max()

    if max_val == min_val:
        return pd.Series(0.5, index=values.index)

    return (values - min_val) / (max_val - min_val)


def main():

    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH)
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "", regex=False)
    )

    required = ["destinationname", "state", "type", "budget"]

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    for col in required:
        df[col] = df[col].fillna("").astype(str).str.strip()

    df = df[df["destinationname"] != ""].copy()
    df = df.drop_duplicates(
        subset=["destinationname", "state", "type", "budget"]
    ).reset_index(drop=True)

    if "rating" not in df.columns:
        df["rating"] = 0

    if "popularityscore" not in df.columns:
        df["popularityscore"] = 0

    df["rating_normalized"] = normalize(df["rating"])
    df["popularity_normalized"] = normalize(df["popularityscore"])

    print("Loading Sentence Transformer...")

    model = SentenceTransformer(MODEL_NAME)

    destination_text = (
        df["destinationname"] + " " +
        df["state"] + " " +
        df["type"] + " " +
        df["budget"]
    )

    embeddings = model.encode(
        destination_text.tolist(),
        normalize_embeddings=True,
        show_progress_bar=True
    )

    # Create a manageable set of preference queries.
    combinations = (
        df[["state", "type", "budget"]]
        .drop_duplicates()
        .head(30)
        .reset_index(drop=True)
    )

    records = []

    for query_id, row in combinations.iterrows():

        query = (
            f"Find {row['budget']} budget "
            f"{row['type']} destinations in {row['state']}"
        )

        query_embedding = model.encode(
            [query],
            normalize_embeddings=True
        )[0]

        semantic_scores = embeddings @ query_embedding

        for index, candidate in df.iterrows():

            state_match = int(
                candidate["state"].lower() == row["state"].lower()
            )

            type_match = int(
                candidate["type"].lower() == row["type"].lower()
            )

            budget_match = int(
                candidate["budget"].lower() == row["budget"].lower()
            )

            relevance = (
                2 if state_match and type_match and budget_match
                else 1 if state_match or type_match or budget_match
                else 0
            )

            records.append({
                "query_id": query_id,
                "query": query,
                "destinationname": candidate["destinationname"],
                "semantic_score": float(semantic_scores[index]),
                "rating_normalized": float(
                    candidate["rating_normalized"]
                ),
                "popularity_normalized": float(
                    candidate["popularity_normalized"]
                ),
                "budget_match": budget_match,
                "state_match": state_match,
                "type_match": type_match,
                "relevance": relevance
            })

    result = pd.DataFrame(records)

    result.to_csv(OUTPUT_PATH, index=False)

    print("Training data created successfully!")
    print("Total records:", len(result))
    print("Query groups:", result["query_id"].nunique())
    print("Relevance distribution:")
    print(result["relevance"].value_counts().sort_index())


if __name__ == "__main__":
    main()
