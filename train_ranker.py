
import pandas as pd
from ranking_model import train_ranker

DATA_PATH = "training_data.csv"
MODEL_PATH = "xgb_ranker.pkl"


def main():

    print("Loading training data...")

    data = pd.read_csv(DATA_PATH)

    required_columns = [
        "query_id",
        "relevance",
        "semantic_score",
        "rating_normalized",
        "popularity_normalized",
        "budget_match",
        "state_match",
        "type_match"
    ]

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    print("Training XGBoost Learning-to-Rank model...")

    model = train_ranker(
        training_data=data,
        model_path=MODEL_PATH
    )

    print("Model training completed.")
    print(f"Model saved as {MODEL_PATH}")


if __name__ == "__main__":
    main()
