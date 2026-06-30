"""
preprocess.py
-------------
Loads the ISOT Fake/Real news dataset (Fake.csv + True.csv), merges them,
cleans the text, and saves a single processed CSV ready for training.

Usage:
    python src/preprocess.py
"""

import os

import pandas as pd

from utils import preprocess_text

DATASET_DIR = os.path.join(os.path.dirname(__file__), "..", "dataset")
FAKE_PATH = os.path.join(DATASET_DIR, "Fake.csv")
TRUE_PATH = os.path.join(DATASET_DIR, "True.csv")
OUTPUT_PATH = os.path.join(DATASET_DIR, "processed.csv")


def load_data() -> pd.DataFrame:
    """Load Fake.csv and True.csv and merge them with a 'label' column.

    label = 0 -> Fake
    label = 1 -> Real
    """
    if not os.path.exists(FAKE_PATH) or not os.path.exists(TRUE_PATH):
        raise FileNotFoundError(
            "Could not find Fake.csv / True.csv in the dataset/ folder.\n"
            "Download the ISOT Fake and Real News Dataset from Kaggle and "
            "place Fake.csv and True.csv inside the dataset/ directory:\n"
            "https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset"
        )

    fake_df = pd.read_csv(FAKE_PATH)
    true_df = pd.read_csv(TRUE_PATH)

    fake_df["label"] = 0
    true_df["label"] = 1

    df = pd.concat([fake_df, true_df], axis=0, ignore_index=True)
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Drop nulls/duplicates and build a combined, cleaned text column."""
    df = df.dropna(subset=["title", "text"]).copy()
    df = df.drop_duplicates(subset=["title", "text"])

    # Combine title + text for richer signal
    df["content"] = df["title"].astype(str) + " " + df["text"].astype(str)

    print("Cleaning and preprocessing text... this may take a few minutes.")
    df["clean_text"] = df["content"].apply(preprocess_text)

    # Remove rows that became empty after cleaning
    df = df[df["clean_text"].str.strip().astype(bool)]

    # Shuffle the dataset
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


def main():
    print("Loading dataset...")
    df = load_data()
    print(f"Loaded {len(df)} total articles "
          f"({(df['label'] == 0).sum()} fake, {(df['label'] == 1).sum()} real).")

    df = clean_dataset(df)

    out_df = df[["title", "text", "clean_text", "label"]]
    out_df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved processed dataset to {OUTPUT_PATH} ({len(out_df)} rows).")


if __name__ == "__main__":
    main()
