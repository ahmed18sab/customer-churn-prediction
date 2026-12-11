"""Step 1: load and clean the raw data.

What "cleaning" means here:
  1. Rename columns to snake_case  ("Usage Frequency" -> "usage_frequency").
  2. Drop rows that are completely empty (the Kaggle training file has one).
  3. Drop exact duplicate rows.
  4. Fix text categories (extra spaces, inconsistent capitals).
  5. Fix data types (numbers stored as floats like 2.0 -> int where sensible).
  6. Remove impossible values (negative ages/spend, tenure 0 etc.) -> set to NaN,
     later filled by the imputer inside the pipeline.
  7. Drop the ID column (it identifies a customer, it does not explain churn).
"""
from __future__ import annotations
import re
import pandas as pd
from . import config as C


def to_snake(name: str) -> str:
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", name.strip())   # CustomerID -> Customer_ID
    name = re.sub(r"[^0-9a-zA-Z]+", "_", name)
    return name.strip("_").lower()


def find_file(name: str):
    path = C.DATA_DIR / name
    if path.exists():
        return path
    # fall back: any csv containing 'train' / 'test' in its name
    key = "train" if "train" in name else "test"
    hits = sorted(p for p in C.DATA_DIR.glob("*.csv") if key in p.name.lower())
    if not hits:
        raise FileNotFoundError(f"Put {name} inside {C.DATA_DIR}")
    return hits[0]


def load_raw():
    train = pd.read_csv(find_file(C.TRAIN_FILE))
    test = pd.read_csv(find_file(C.TEST_FILE))
    return train, test


def clean(df: pd.DataFrame, log: dict | None = None) -> pd.DataFrame:
    log = {} if log is None else log
    df = df.copy()
    df.columns = [to_snake(c) for c in df.columns]
    log["rows_in"] = len(df)

    # 2. completely empty rows
    empty = df.isna().all(axis=1)
    log["empty_rows_dropped"] = int(empty.sum())
    df = df[~empty]

    # rows with no target can't be used for supervised learning
    no_target = df[C.TARGET].isna()
    log["rows_without_target_dropped"] = int(no_target.sum())
    df = df[~no_target]

    # 3. duplicates (ignore the ID so the same customer twice is caught)
    cols = [c for c in df.columns if c != C.ID_COL]
    dup = df.duplicated(subset=cols)
    log["duplicates_dropped"] = int(dup.sum())
    df = df[~dup]

    # 4. tidy categories
    for col in C.CATEGORICAL_RAW:
        df[col] = df[col].astype("string").str.strip().str.title()

    # 5./6. numeric types + impossible values
    for col in C.NUMERIC_RAW:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    bad = ((df["age"] < 10) | (df["age"] > 100)) | (df["tenure"] <= 0) | (df["total_spend"] < 0)
    log["rows_with_impossible_values"] = int(bad.sum())
    df.loc[df["age"].lt(10) | df["age"].gt(100), "age"] = pd.NA
    df.loc[df["tenure"].le(0), "tenure"] = pd.NA
    df.loc[df["total_spend"].lt(0), "total_spend"] = pd.NA

    df[C.TARGET] = df[C.TARGET].astype(int)

    # 7. ID column out
    df = df.drop(columns=[C.ID_COL], errors="ignore")

    log["missing_after_clean"] = {k: int(v) for k, v in df.isna().sum().items() if v}
    log["rows_out"] = len(df)
    return df.reset_index(drop=True)


def load_clean():
    """Return (train_df, external_test_df, cleaning_log)."""
    tr_raw, te_raw = load_raw()
    log = {"train": {}, "test": {}}
    return clean(tr_raw, log["train"]), clean(te_raw, log["test"]), log
