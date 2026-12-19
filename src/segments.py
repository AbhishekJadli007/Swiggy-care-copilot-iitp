"""Part B (task 1): customer segmentation with K-Means.

Customers are described by three behavioural columns, standardised, and
clustered for K = 2..6. The final model is saved with its scaler in
models/segmenter.pkl together with the business names of the segments, and
the customer -> segment mapping is saved so that one new order can be given
its segment by looking up its customer_id.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.data import PROCESSED_DIR, ROOT
from src.features import FEATURES_CSV

SEGMENT_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
K_RANGE = range(2, 7)
FINAL_K = 3
RANDOM_STATE = 42

MODELS_DIR = ROOT / "models"
SEGMENTER_PKL = MODELS_DIR / "segmenter.pkl"
CUSTOMER_SEGMENTS_CSV = PROCESSED_DIR / "customer_segments.csv"
ORDERS_MODEL_CSV = PROCESSED_DIR / "orders_model.csv"


def customer_table(orders: pd.DataFrame) -> pd.DataFrame:
    """One row per customer_id with the three segmentation columns.

    The columns are customer attributes repeated on every order, so the first
    value per customer is the customer's value.
    """
    cust = orders.groupby("customer_id", sort=True)[SEGMENT_COLS].first()
    assert cust.groupby(level=0).size().max() == 1
    return cust


def k_search(cust: pd.DataFrame) -> pd.DataFrame:
    """Inertia and silhouette for every K in K_RANGE on standardised columns."""
    X = StandardScaler().fit_transform(cust[SEGMENT_COLS])
    rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(X)
        rows.append({"K": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows).set_index("K")


def name_segments(profile: pd.DataFrame) -> dict[int, str]:
    """Give each cluster a business name from its centroid profile.

    Rules (relative to the other clusters): the cluster with the highest mean
    order value is 'Premium Spenders'; of the rest, the one with the most
    orders in 90 days is 'Loyal Regulars'; the shortest-tenure one is
    'New Occasional'. Any further clusters are named by their rank.
    """
    names: dict[int, str] = {}
    remaining = list(profile.index)
    premium = profile.loc[remaining, "avg_order_value_inr"].idxmax()
    names[premium] = "Premium Spenders"
    remaining.remove(premium)
    loyal = profile.loc[remaining, "orders_last_90d"].idxmax()
    names[loyal] = "Loyal Regulars"
    remaining.remove(loyal)
    if remaining:
        new = profile.loc[remaining, "customer_tenure_days"].idxmin()
        names[new] = "New Occasional"
        remaining.remove(new)
    for i, seg in enumerate(remaining, start=1):
        names[seg] = f"Other {i}"
    return names


def fit_segmenter(cust: pd.DataFrame, k: int = FINAL_K) -> dict:
    """Fit scaler + K-Means and return the bundle that is saved to disk."""
    scaler = StandardScaler().fit(cust[SEGMENT_COLS])
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(scaler.transform(cust[SEGMENT_COLS]))
    profile = cust.assign(cluster=km.labels_).groupby("cluster")[SEGMENT_COLS].mean()
    names = name_segments(profile)
    return {"scaler": scaler, "kmeans": km, "columns": SEGMENT_COLS, "names": names}


def assign_segment(bundle: dict, rows: pd.DataFrame) -> pd.Series:
    """Segment name(s) for rows holding the three columns (used for unseen customers)."""
    labels = bundle["kmeans"].predict(bundle["scaler"].transform(rows[bundle["columns"]]))
    return pd.Series([bundle["names"][int(l)] for l in labels], index=rows.index, name="segment")


def segment_profile(orders_model: pd.DataFrame) -> pd.DataFrame:
    """Per segment: customers, mean of the three columns (customer level) and order-level refund rate."""
    cust = orders_model.groupby("customer_id").agg(segment=("segment", "first"),
                                                   **{c: (c, "first") for c in SEGMENT_COLS})
    prof = cust.groupby("segment").agg(customers=("segment", "size"),
                                       **{f"mean_{c}": (c, "mean") for c in SEGMENT_COLS})
    orders = orders_model.groupby("segment")["refund_requested"].agg(orders="size", refunds="sum", refund_rate="mean")
    prof = prof.join(orders)
    prof["refund_rate_pct"] = prof.pop("refund_rate") * 100
    return prof


def run_segmentation() -> dict:
    """Run task 1 end to end and save every artefact. Returns what the report needs."""
    feats = pd.read_csv(FEATURES_CSV)
    cust = customer_table(feats)
    search = k_search(cust)
    bundle = fit_segmenter(cust, FINAL_K)

    mapping = pd.DataFrame({"customer_id": cust.index,
                            "segment": assign_segment(bundle, cust).values})
    mapping.to_csv(CUSTOMER_SEGMENTS_CSV, index=False)

    orders_model = feats.merge(mapping, on="customer_id", how="left", validate="many_to_one")
    assert orders_model["segment"].notna().all() and len(orders_model) == len(feats)
    orders_model.to_csv(ORDERS_MODEL_CSV, index=False)

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, SEGMENTER_PKL)
    centroids = pd.DataFrame(bundle["scaler"].inverse_transform(bundle["kmeans"].cluster_centers_),
                             columns=SEGMENT_COLS)
    centroids.index = [bundle["names"][i] for i in range(len(centroids))]
    return {"customers": cust, "search": search, "bundle": bundle, "mapping": mapping,
            "orders_model": orders_model, "profile": segment_profile(orders_model), "centroids": centroids}


def lookup_segment(customer_id: str, order: dict | None = None) -> str:
    """Segment for one customer: mapping lookup first, K-Means prediction as a fallback for new customers."""
    mapping = pd.read_csv(CUSTOMER_SEGMENTS_CSV)
    hit = mapping.loc[mapping["customer_id"] == customer_id, "segment"]
    if len(hit):
        return str(hit.iloc[0])
    if order is None:
        raise KeyError(f"unknown customer_id {customer_id} and no order attributes to assign a segment")
    bundle = joblib.load(SEGMENTER_PKL)
    return str(assign_segment(bundle, pd.DataFrame([{c: order[c] for c in SEGMENT_COLS}])).iloc[0])


if __name__ == "__main__":
    out = run_segmentation()
    print(out["search"].round(4).to_string())
    print(out["profile"].round(2).to_string())
