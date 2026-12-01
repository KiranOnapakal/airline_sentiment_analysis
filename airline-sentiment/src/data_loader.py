"""
data_loader.py
--------------
Loads the raw Kaggle CSV, removes duplicate tweets, and produces a fixed,
stratified train / validation / test split that every model shares.

Run directly:  python -m src.data_loader
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def load_raw() -> pd.DataFrame:
    """Read Tweets.csv and keep only the columns used in the study."""
    if not C.RAW_CSV.exists():
        raise FileNotFoundError(
            f"{C.RAW_CSV} not found. Download 'Tweets.csv' from "
            "https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment "
            "and place it in the data/ folder.")
    df = pd.read_csv(C.RAW_CSV)
    cols = ["tweet_id", "text", "airline", "airline_sentiment",
            "airline_sentiment_confidence", "negativereason",
            "retweet_count", "tweet_created"]
    df = df[cols].copy()
    df["tweet_created"] = pd.to_datetime(df["tweet_created"].str[:19])
    # Data-quality fix: in the public release the tweets labelled "Delta" are in
    # fact addressed to @JetBlue (2,218 of 2,222 mention @JetBlue, only 6 mention
    # @Delta). The airline field is used only for descriptive/business analyses
    # (never as a model feature), so we relabel it to the correct carrier.
    df["airline"] = df["airline"].replace({"Delta": "JetBlue"})
    return df


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """
    The raw file contains duplicated rows (same tweet scraped twice) and
    retweets with identical text. Keeping them would let the *same* text
    appear in both train and test -> optimistic (leaky) scores.
    We keep the first occurrence of each unique text.
    """
    before = len(df)
    df = df.drop_duplicates(subset="tweet_id")
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    print(f"[data] removed {before - len(df)} duplicate rows -> {len(df)} tweets")
    return df


def make_splits(df: pd.DataFrame, save: bool = True):
    """Stratified 70 / 15 / 15 split (stratified on the sentiment label)."""
    train_val, test = train_test_split(
        df, test_size=C.TEST_SIZE, stratify=df["airline_sentiment"],
        random_state=C.SEED)
    rel_val = C.VAL_SIZE / (1 - C.TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=rel_val, stratify=train_val["airline_sentiment"],
        random_state=C.SEED)
    if save:
        for name, part in [("train", train), ("val", val), ("test", test)]:
            part.to_csv(C.SPLIT_DIR / f"{name}.csv", index=False)
    print(f"[data] train={len(train)}  val={len(val)}  test={len(test)}")
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def load_splits():
    """Load the saved splits (creating them first if needed)."""
    paths = [C.SPLIT_DIR / f"{n}.csv" for n in ("train", "val", "test")]
    if not all(p.exists() for p in paths):
        return make_splits(deduplicate(load_raw()))
    return tuple(pd.read_csv(p, parse_dates=["tweet_created"]) for p in paths)


if __name__ == "__main__":
    make_splits(deduplicate(load_raw()))
