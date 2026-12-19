"""Parts B and F: load versioned refund-risk models and score orders.

* ``load_model("v1" | "v2")`` loads models/model_v1.pkl or models/model_v2.pkl.
* ``predict_one(order_dict)`` scores one cleaned order (real-time path).
* ``predict_batch(input_csv, output_csv)`` scores a whole file (batch path).

Both paths use the same Part A functions (``build_features``), the same
segment lookup (customer_segments.csv) and the same column order, so their
probabilities agree to floating-point precision.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data import ROOT, load_cleaning_params, prepare_single_order
from src.features import build_features
from src.segments import CUSTOMER_SEGMENTS_CSV, SEGMENT_COLS, SEGMENTER_PKL, assign_segment

MODELS_DIR = ROOT / "models"
MODEL_FILES = {"v1": MODELS_DIR / "model_v1.pkl", "v2": MODELS_DIR / "model_v2.pkl"}
DEFAULT_VERSION = "v2"

# Cheapest threshold in the Part B cost table (FP = INR 15, FN = INR 120),
# docs/modelling_report.md section 6. Chosen on the test set, as the brief asks.
RISK_THRESHOLD = 0.2


@lru_cache(maxsize=4)
def load_model(version: str = DEFAULT_VERSION):
    """Load a serialized model by version name ("v1" or "v2")."""
    if version not in MODEL_FILES:
        raise ValueError(f"unknown model version {version!r}; use one of {sorted(MODEL_FILES)}")
    return joblib.load(MODEL_FILES[version])


@lru_cache(maxsize=1)
def _feature_columns() -> list[str]:
    return json.loads((MODELS_DIR / "feature_columns.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _segment_map() -> dict[str, str]:
    m = pd.read_csv(CUSTOMER_SEGMENTS_CSV)
    return dict(zip(m["customer_id"], m["segment"]))


@lru_cache(maxsize=1)
def _segmenter() -> dict:
    return joblib.load(SEGMENTER_PKL)


def _segments_for(orders: pd.DataFrame) -> pd.Series:
    """Segment per order: customer_segments.csv lookup, K-Means fallback for unseen customers."""
    seg = orders["customer_id"].map(_segment_map())
    missing = seg.isna()
    if missing.any():
        seg[missing] = assign_segment(_segmenter(), orders.loc[missing, SEGMENT_COLS].astype(float))
    return seg


def _model_frame(clean_orders: pd.DataFrame) -> pd.DataFrame:
    """Cleaned orders -> the exact numeric matrix the models were trained on."""
    from src.train import model_matrix  # local import keeps predict light at import time
    feats = build_features(clean_orders)
    feats["segment"] = _segments_for(clean_orders).values
    X = model_matrix(feats, sorted(_segmenter()["names"].values()))
    return X[_feature_columns()]


def predict_proba_frame(clean_orders: pd.DataFrame, version: str = DEFAULT_VERSION) -> np.ndarray:
    """Refund-risk probabilities for a frame of cleaned orders."""
    return load_model(version).predict_proba(_model_frame(clean_orders))[:, 1]


def predict_one(order_dict: dict, version: str = DEFAULT_VERSION) -> float:
    """Risk probability for one cleaned order.

    ``order_dict`` holds the columns of a cleaned order except refund_requested
    (customer_id included). order_date may be a date string (YYYY-MM-DD or
    DD-MM-YYYY) or a datetime. A missing restaurant_rating / customer_age is
    filled with the Part A medians, and is_high_value_order is derived with the
    saved IQR fence when absent.
    """
    order = dict(order_dict)
    order.pop("refund_requested", None)
    od = order.get("order_date")
    if isinstance(od, str) and len(od) == 10 and od[2] == "-" and od[5] == "-":
        order["order_date"] = pd.to_datetime(od, format="%d-%m-%Y")
    row = prepare_single_order(order)
    return float(predict_proba_frame(row, version)[0])


def is_risky(probability: float, threshold: float = RISK_THRESHOLD) -> bool:
    return bool(probability >= threshold)


def predict_batch(input_csv: str | Path, output_csv: str | Path, version: str = DEFAULT_VERSION) -> pd.DataFrame:
    """Score every order in ``input_csv`` (cleaned-order columns) and write
    order_id, risk_probability and is_risky to ``output_csv``.

    Returns the same DataFrame, holding the in-memory float64 probabilities.
    """
    clean = pd.read_csv(input_csv, parse_dates=["order_date"])
    proba = predict_proba_frame(clean.drop(columns=["refund_requested"], errors="ignore"), version)
    out = pd.DataFrame({"order_id": clean["order_id"], "risk_probability": proba,
                        "is_risky": proba >= RISK_THRESHOLD})
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False, float_format="%.12f")
    return out


if __name__ == "__main__":
    from src.data import CLEAN_ORDERS, PROCESSED_DIR
    res = predict_batch(CLEAN_ORDERS, PROCESSED_DIR / "risk_scores.csv")
    print(res.head(), "\nflagged:", int(res["is_risky"].sum()), "of", len(res))
