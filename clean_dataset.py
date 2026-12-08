
import pandas as pd

INPUT_PATH = "holiday_destination_india_dataset.csv"
OUTPUT_PATH = "holiday_destination_india_cleaned.csv"


def get_mode(series):
    values = series.dropna().astype(str).str.strip()
    values = values[values != ""]

    if values.empty:
        return None

    return values.mode().iloc[0]


def main():
    print("Loading original dataset...")

    df = pd.read_csv(INPUT_PATH)

    # Standardize column names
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
        "rating",
        "popularityscore",
        "averagecost"
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Clean text fields
    for col in ["destinationname", "state", "type", "budget"]:
        df[col] = df[col].fillna("").astype(str).str.strip()

    # Remove incomplete records
    df = df[
        (df["destinationname"] != "") &
        (df["state"] != "")
    ].copy()

    # Convert numeric columns
    numeric_columns = [
        "rating",
        "popularityscore",
        "averagecost"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Group repeated destination records
    aggregations = {
    "type": get_mode,
    "budget": get_mode,
    "rating": "median",
    "popularityscore": "median",
    "averagecost": "median"
    }

    if "besttimetovisit" in df.columns:
        aggregations["besttimetovisit"] = get_mode
    
    cleaned = (
        df.groupby(
            ["destinationname", "state"],
            as_index=False
        )
        .agg(aggregations)
    )

    # Correct known Maharashtra destination category
    category_corrections = {
        "lonavala": "Mountain"
    }

    for index, row in cleaned.iterrows():
        destination = row["destinationname"].strip().lower()

        if (
            row["state"].strip().lower() == "maharashtra"
            and destination in category_corrections
        ):
            cleaned.at[index, "type"] = (
                category_corrections[destination]
            )

    # Standardize category and budget labels
    cleaned["type"] = cleaned["type"].str.title()
    cleaned["budget"] = cleaned["budget"].str.title()

    # Remove duplicate destination-state records
    cleaned = cleaned.drop_duplicates(
        subset=["destinationname", "state"]
    ).reset_index(drop=True)

    # Save cleaned dataset
    cleaned.to_csv(OUTPUT_PATH, index=False)

    print("\nDataset cleaning completed!")
    print("Original records:", len(df))
    print("Cleaned records:", len(cleaned))
    print("Unique destinations:", cleaned["destinationname"].nunique())
    print("States represented:", cleaned["state"].nunique())

    print("\nBudget distribution:")
    print(cleaned["budget"].value_counts())

    print("\nCategory distribution:")
    print(cleaned["type"].value_counts())

    print("\nMaharashtra destinations:")
    maharashtra = cleaned[
        cleaned["state"].str.lower() == "maharashtra"
    ]

    print(
        maharashtra[
            ["destinationname", "type", "budget"]
        ].to_string(index=False)
    )

    print("\nMaharashtra + Mountain + Low budget:")
    matches = cleaned[
        (cleaned["state"].str.lower() == "maharashtra") &
        (cleaned["type"].str.lower() == "mountain") &
        (cleaned["budget"].str.lower() == "low")
    ]

    print(matches[
        ["destinationname", "state", "type", "budget"]
    ].to_string(index=False))

    print("\nSaved as:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
