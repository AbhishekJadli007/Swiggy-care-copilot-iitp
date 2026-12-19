"""Part E: the four agent tools. Each is a plain function returning a dict.

Invalid or unknown order IDs never raise: the tools return {"error": ...}.
"""
from __future__ import annotations

import re
from functools import lru_cache

import pandas as pd

from src.data import CLEAN_ORDERS, load_clean_orders
from src.predict import DEFAULT_VERSION, RISK_THRESHOLD, predict_one
from src.rag import retrieve

ORDER_ID_PATTERN = re.compile(r"^ORD\d{6}$")
P01_TIERS = [(60, 100), (30, 50)]          # (minimum delay in minutes, INR credit), highest first


@lru_cache(maxsize=1)
def _orders() -> pd.DataFrame:
    return load_clean_orders(CLEAN_ORDERS).set_index("order_id", drop=False)


def validate_order_id(order_id) -> str | None:
    """Return an error message if ``order_id`` is not 'ORD' followed by exactly six digits."""
    if not isinstance(order_id, str) or not ORDER_ID_PATTERN.fullmatch(order_id.strip()):
        return f"Malformed order ID {order_id!r}: expected ORD followed by exactly six digits, e.g. ORD000123."
    return None


def get_order_details(order_id: str) -> dict:
    """Look an order up in data/processed/orders_clean.csv.

    Returns order_id, city, payment_mode, promised_eta_min, actual_delivery_min,
    delay_min, order_value_inr and membership_level; or {"error": ...} when the
    ID is malformed or not found.
    """
    err = validate_order_id(order_id)
    if err:
        return {"error": err, "order_id": order_id}
    order_id = order_id.strip()
    if order_id not in _orders().index:
        return {"error": f"Order {order_id} was not found.", "order_id": order_id}
    r = _orders().loc[order_id]
    return {"order_id": order_id, "city": str(r["city"]), "payment_mode": str(r["payment_mode"]),
            "promised_eta_min": int(r["promised_eta_min"]), "actual_delivery_min": int(r["actual_delivery_min"]),
            "delay_min": int(r["actual_delivery_min"] - r["promised_eta_min"]),
            "order_value_inr": int(r["order_value_inr"]), "membership_level": str(r["membership_level"])}


def compensation_for_delay(delay_min: int) -> int:
    """Policy P01: INR 100 for a delay of 60+ minutes, INR 50 for 30+ minutes, else INR 0."""
    for minimum, inr in P01_TIERS:
        if delay_min >= minimum:
            return inr
    return 0


def check_delay_compensation(order_id: str) -> dict:
    """Apply policy P01 exactly to an order.

    Returns order_id, promised_eta_min, actual_delivery_min, delay_min,
    compensation_inr and policy_id ("P01"); or {"error": ...}.
    """
    d = get_order_details(order_id)
    if "error" in d:
        return d
    return {"order_id": d["order_id"], "promised_eta_min": d["promised_eta_min"],
            "actual_delivery_min": d["actual_delivery_min"], "delay_min": d["delay_min"],
            "compensation_inr": compensation_for_delay(d["delay_min"]), "policy_id": "P01"}


def predict_refund_risk(order_id: str) -> dict:
    """Refund-risk probability of an order from models/model_v2.pkl.

    Builds the order's features with the Part A functions (via predict_one) and
    returns order_id, risk_probability, risk_threshold, is_high_risk
    (probability >= RISK_THRESHOLD) and model_version; or {"error": ...}.
    """
    err = validate_order_id(order_id)
    if err:
        return {"error": err, "order_id": order_id}
    if order_id not in _orders().index:
        return {"error": f"Order {order_id} was not found.", "order_id": order_id}
    row = _orders().loc[order_id].drop(labels=["refund_requested"]).to_dict()
    p = predict_one(row, version=DEFAULT_VERSION)
    return {"order_id": order_id, "risk_probability": round(p, 6), "risk_threshold": RISK_THRESHOLD,
            "is_high_risk": bool(p >= RISK_THRESHOLD), "model_version": DEFAULT_VERSION}


def search_policy(query: str) -> dict:
    """Retrieve the top-3 policy sections for ``query`` (Part D retrieval).

    Returns {"query", "results": [{policy_id, text, score}, ...]} sorted by score.
    """
    if not isinstance(query, str) or not query.strip():
        return {"error": "Empty query.", "query": query}
    res = retrieve(query, k=3)
    return {"query": query, "results": [{"policy_id": r["policy_id"], "text": r["text"], "score": round(r["score"], 6)}
                                        for r in res]}


TOOLS = {"get_order_details": get_order_details, "check_delay_compensation": check_delay_compensation,
         "predict_refund_risk": predict_refund_risk, "search_policy": search_policy}
