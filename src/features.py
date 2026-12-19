"""Part A: feature engineering on the cleaned orders.

``build_features`` is deterministic and row-wise (no statistics are learned
from the data), so it can be applied to the full table, to the training part,
or to one new order in the API with identical results. Scaling is deliberately
NOT done here: it is learned inside the Part B modelling pipeline from the
training rows only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data import PROCESSED_DIR, load_clean_orders

FEATURES_CSV = PROCESSED_DIR / "orders_features.csv"

# Manually chosen distance bands (km). Raw distances are clipped to 0.4-14.0
# by the generator; the outer edges 0 and 15 leave margin so every row lands
# in a band. Intervals are right-closed: (0, 2], (2, 4], (4, 6], (6, 9], (9, 15].
DISTANCE_EDGES = [0.0, 2.0, 4.0, 6.0, 9.0, 15.0]
DISTANCE_LABELS = ["0-2 km", "2-4 km", "4-6 km", "6-9 km", "9-15 km"]

# Ordinal mapping that preserves Basic < Silver < Gold.
MEMBERSHIP_ORDER = {"Basic": 0, "Silver": 1, "Gold": 2}

# Fixed category lists so a single order produces the same one-hot columns
# as the full table (needed by predict_one in Part B/F).
NOMINAL_CATEGORIES = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["Biryani", "Chinese", "Desserts", "Fast Food", "North Indian", "South Indian"],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}

ID_COLUMNS = ["order_id", "customer_id"]
TARGET = "refund_requested"

NUMERIC_PASSTHROUGH = [
    "order_hour", "items_count", "order_value_inr", "delivery_distance_km",
    "promised_eta_min", "actual_delivery_min", "restaurant_rating", "customer_age",
    "customer_tenure_days", "orders_last_90d", "avg_order_value_inr",
]


def one_hot_columns() -> list[str]:
    """Names of every one-hot column build_features creates, in order."""
    return [f"{col}_{cat}" for col, cats in NOMINAL_CATEGORIES.items() for cat in cats]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the model-ready feature table from cleaned orders.

    Returns a new DataFrame with: ids and target (if present); the numeric
    passthrough columns; is_high_value_order; order_month, order_dayofweek,
    is_weekend; delay_min, delay_ratio, value_per_item; distance_band;
    membership_level_code; one-hot columns for city_tier, cuisine_category,
    payment_mode and weather.
    """
    src = df.copy()
    date = pd.to_datetime(src["order_date"])

    out = pd.DataFrame(index=src.index)
    for col in ID_COLUMNS:
        out[col] = src[col]
    if TARGET in src:
        out[TARGET] = src[TARGET].astype(int)

    for col in NUMERIC_PASSTHROUGH:
        out[col] = src[col]
    out["is_high_value_order"] = src["is_high_value_order"].astype(bool)

    # date-time features
    out["order_month"] = date.dt.month
    out["order_dayofweek"] = date.dt.day_of_week         # Monday = 0
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)

    # derived features
    out["delay_min"] = src["actual_delivery_min"] - src["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / src["promised_eta_min"]
    out["value_per_item"] = src["order_value_inr"] / src["items_count"]

    # binned distance
    out["distance_band"] = pd.cut(src["delivery_distance_km"], bins=DISTANCE_EDGES,
                                  labels=DISTANCE_LABELS, right=True, include_lowest=True).astype(str)

    # ordinal encoding
    out["membership_level_code"] = src["membership_level"].map(MEMBERSHIP_ORDER).astype(int)

    # one-hot encoding with fixed categories
    for col, cats in NOMINAL_CATEGORIES.items():
        values = pd.Categorical(src[col], categories=cats)
        if pd.isna(values).any():
            bad = sorted(set(src[col][pd.isna(values)].astype(str)))
            raise ValueError(f"unknown {col} value(s): {bad}")
        for cat in cats:
            out[f"{col}_{cat}"] = (src[col] == cat).astype(int)

    if out["distance_band"].isin(["nan"]).any():
        raise ValueError("delivery_distance_km outside the distance band edges")
    return out


def save_features(path: str | Path = FEATURES_CSV) -> pd.DataFrame:
    """Build features from data/processed/orders_clean.csv and save them."""
    feats = build_features(load_clean_orders())
    feats.to_csv(path, index=False)
    return feats


if __name__ == "__main__":
    f = save_features()
    print("orders_features", f.shape)
    print(f["distance_band"].value_counts().sort_index().to_string())
