"""Part A: reading, auditing and cleaning the raw Swiggy-style care data.

Every function here is importable, e.g. ``from src.data import clean_orders``.
Nothing in this module ever writes to ``data/raw/``; cleaned output goes to
``data/processed/``.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_ORDERS = RAW_DIR / "orders.csv"
RAW_TICKETS = RAW_DIR / "tickets.csv"
POLICIES = RAW_DIR / "policies.md"
CLEAN_ORDERS = PROCESSED_DIR / "orders_clean.csv"
CLEANING_PARAMS = PROCESSED_DIR / "cleaning_params.json"

DATE_FORMAT = "%d-%m-%Y"          # order_date is stored as DD-MM-YYYY text
IQR_K = 1.5                        # Tukey fence multiplier


def read_orders(path: str | Path = RAW_ORDERS) -> pd.DataFrame:
    """Read the orders CSV exactly as stored (order_date stays text)."""
    return pd.read_csv(path)


def read_tickets(path: str | Path = RAW_TICKETS) -> pd.DataFrame:
    """Read the care tickets CSV."""
    return pd.read_csv(path)


def iqr_fences(s: pd.Series, k: float = IQR_K) -> tuple[float, float]:
    """Return (lower, upper) Tukey fences Q1 - k*IQR and Q3 + k*IQR, ignoring NaN."""
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def audit_orders(df: pd.DataFrame) -> dict:
    """Audit a raw orders frame.

    Returns a dict with keys:
      shape        -- (rows, columns)
      dtypes       -- Series: column -> dtype string
      missing      -- Series: column -> count of missing cells
      duplicates   -- int: number of fully duplicated rows (beyond the first copy)
      describe     -- DataFrame: df.describe() of the numeric columns
    """
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "duplicates": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def fill_values(df: pd.DataFrame) -> dict:
    """The statistics used to impute missing values (computed on de-duplicated rows).

    * restaurant_rating -> median: the rating is bounded (2.5 to 5.0) and
      clipped at both ends, so the median is a robust typical value that is
      itself a real rating on the 0.1 grid.
    * customer_age -> median: ages are an integer 18-65 range; the median is a
      robust, plausible whole-number age and is not pulled by the tails.
    """
    return {
        "restaurant_rating": float(df["restaurant_rating"].median()),
        "customer_age": float(df["customer_age"].median()),
    }


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw orders.

    1. Drop exact duplicate rows, keeping the first occurrence.
    2. Parse order_date with the explicit DD-MM-YYYY format.
    3. Impute restaurant_rating and customer_age with their medians.
    4. Flag (not delete) order_value_inr outliers by the 1.5 x IQR rule in
       a boolean column is_high_value_order.

    Returns 4,000 rows, no missing values and a unique order_id.
    """
    out = df.drop_duplicates(keep="first").reset_index(drop=True).copy()
    out["order_date"] = pd.to_datetime(out["order_date"], format=DATE_FORMAT)
    fills = fill_values(out)
    for col, val in fills.items():
        out[col] = out[col].fillna(val)
    lo, hi = iqr_fences(out["order_value_inr"])
    out["is_high_value_order"] = (out["order_value_inr"] < lo) | (out["order_value_inr"] > hi)

    assert out["order_id"].is_unique, "order_id must be unique after de-duplication"
    assert int(out.isna().sum().sum()) == 0, "no missing values may remain"
    return out


def save_clean_orders(path: str | Path = CLEAN_ORDERS) -> pd.DataFrame:
    """Read the raw orders, clean them and write data/processed/orders_clean.csv."""
    raw = read_orders()
    clean = clean_orders(raw)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(path, index=False, date_format="%Y-%m-%d")
    # Persist the learned cleaning statistics so a single new order (API) is
    # treated exactly like the training rows.
    dedup = raw.drop_duplicates()
    lo, hi = iqr_fences(dedup["order_value_inr"])
    params = {"fill_values": fill_values(dedup), "order_value_lower_fence": lo, "order_value_upper_fence": hi}
    CLEANING_PARAMS.write_text(json.dumps(params, indent=2), encoding="utf-8")
    return clean


def load_cleaning_params() -> dict:
    """Return the imputation values and IQR fences saved by save_clean_orders."""
    return json.loads(CLEANING_PARAMS.read_text(encoding="utf-8"))


def prepare_single_order(order: dict) -> pd.DataFrame:
    """Turn one cleaned-order dict (API / agent input) into a one-row frame that
    build_features accepts: parse the date, fill any missing rating or age with
    the saved medians, and derive is_high_value_order with the saved fences."""
    params = load_cleaning_params()
    row = pd.DataFrame([dict(order)])
    row["order_date"] = pd.to_datetime(row["order_date"], format="mixed", dayfirst=False)
    for col, val in params["fill_values"].items():
        if col not in row or row[col].isna().any():
            row[col] = row.get(col, pd.Series([None])).astype(float).fillna(val)
    if "is_high_value_order" not in row or row["is_high_value_order"].isna().any():
        v = row["order_value_inr"].astype(float)
        row["is_high_value_order"] = (v < params["order_value_lower_fence"]) | (v > params["order_value_upper_fence"])
    return row


def load_clean_orders(path: str | Path = CLEAN_ORDERS) -> pd.DataFrame:
    """Load the processed clean orders with order_date parsed as datetime."""
    return pd.read_csv(path, parse_dates=["order_date"])


if __name__ == "__main__":
    c = save_clean_orders()
    print("orders_clean", c.shape, "missing", int(c.isna().sum().sum()),
          "high_value_flags", int(c["is_high_value_order"].sum()))
