"""Acceptance checks taken from the brief. Run:  python -m pytest -q

They use the committed data and models, so run the pipeline (run_all.sh) first
after any change.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REQUIRED_PATHS = [
    "README.md", "requirements.txt", "app.py", "data/raw/orders.csv", "data/raw/tickets.csv", "data/raw/policies.md",
    "src/generate_data.py", "src/data.py", "src/features.py", "src/segments.py", "src/train.py", "src/predict.py",
    "src/text.py", "src/rag.py", "src/llm.py", "src/tools.py", "src/memory.py", "src/agent.py",
    "models/model_registry.md", "prompts/system_prompt.md", "docs/data_audit.md", "docs/eda_findings.md",
    "docs/modelling_report.md", "docs/text_report.md", "docs/rag_report.md", "docs/agent_report.md", "docs/api_log.md",
]


def test_layout():
    missing = [p for p in REQUIRED_PATHS if not (ROOT / p).exists()]
    assert not missing, missing


def test_requirements_pinned():
    lines = [l.strip() for l in (ROOT / "requirements.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
    assert lines and all(re.fullmatch(r"[A-Za-z0-9_.\-]+==[0-9][\w.]*", l) for l in lines), lines


# ------------------------------------------------------------------ Part A
def test_clean_orders_and_features():
    from src.data import clean_orders, read_orders
    from src.features import build_features, MEMBERSHIP_ORDER
    raw = read_orders()
    assert raw.shape == (4080, 21) and raw.duplicated().sum() == 80
    c = clean_orders(raw)
    assert len(c) == 4000 and c.isna().sum().sum() == 0 and c["order_id"].is_unique
    f = build_features(c)
    for col in ["order_month", "order_dayofweek", "is_weekend", "delay_min", "delay_ratio", "value_per_item",
                "distance_band", "membership_level_code", "customer_id", "order_id", "refund_requested",
                "city_tier_Metro", "payment_mode_Wallet", "weather_Rain", "cuisine_category_Biryani"]:
        assert col in f.columns, col
    assert f["distance_band"].notna().all() and (f["distance_band"] != "nan").all()
    assert MEMBERSHIP_ORDER["Basic"] < MEMBERSHIP_ORDER["Silver"] < MEMBERSHIP_ORDER["Gold"]


# ------------------------------------------------------------------ Part B
def test_models_and_threshold():
    from src.predict import RISK_THRESHOLD, load_model
    assert load_model("v1") is not None and load_model("v2") is not None
    report = (ROOT / "docs" / "modelling_report.md").read_text()
    m = re.search(r"\*\*Cheapest threshold: ([0-9.]+)\*\*", report)
    assert m and float(m.group(1)) == RISK_THRESHOLD


def test_predict_one_matches_batch(tmp_path):
    from src.data import CLEAN_ORDERS, load_clean_orders
    from src.predict import predict_batch, predict_one
    clean = load_clean_orders()
    batch = predict_batch(CLEAN_ORDERS, tmp_path / "scores.csv")
    idx = np.random.default_rng(0).choice(len(clean), 20, replace=False)
    single = np.array([predict_one(clean.iloc[i].drop(labels=["refund_requested"]).to_dict()) for i in idx])
    assert np.abs(batch["risk_probability"].to_numpy()[idx] - single).max() <= 1e-9
    csv = pd.read_csv(tmp_path / "scores.csv")["risk_probability"].to_numpy()[idx]
    assert np.abs(csv - single).max() <= 1e-6


# ------------------------------------------------------------------ Part C
def test_clean_text_on_all_tickets():
    from src.data import read_tickets
    from src.text import clean_text
    for t in read_tickets()["ticket_text"]:
        joined = " ".join(clean_text(t))
        assert not re.search(r"http|www\.|@|#|ord\d|\d|[^\w\s]", joined), (t, joined)


def test_tfidf_manual_formula():
    import math
    from src.text import tfidf_manual
    corpus = ["refund late refund", "late food", "app crash"]
    assert tfidf_manual(corpus, 0, "refund") == pytest.approx(2 / 3 * math.log(3 / 1))


def test_classify_ticket_sanity():
    from src.text import classify_ticket
    cat, conf = classify_ticket("my order has not arrived and it is late")
    assert cat == "late_delivery" and 0 <= conf <= 1


# ------------------------------------------------------------------ Part D
def test_chunkers_cosine_and_retrieve():
    from sklearn.metrics.pairwise import cosine_similarity
    from src.rag import cosine_sim, fixed_chunks, retrieve, section_chunks
    sec = section_chunks()
    assert [c["policy_id"] for c in sec] == [f"P{i:02d}" for i in range(1, 13)]
    assert len(fixed_chunks()) > 12
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(25, 384)), rng.normal(size=(25, 384))
    assert max(abs(cosine_sim(x, y) - cosine_similarity([x], [y])[0, 0]) for x, y in zip(a, b)) < 1e-6
    res = retrieve("refund timeline for UPI", k=3)
    assert [r["score"] for r in res] == sorted([r["score"] for r in res], reverse=True)


def test_prompt_and_mock_llm():
    from src.llm import NO_POLICY, answer, build_prompt, mock_llm
    p = build_prompt("How long does a card refund take?", [{"policy_id": "P02", "text": "P02 - Refund Timelines. Card refunds take 5 to 7 business days."}], [])
    for section in ["### Goal", "### Context", "### Constraint", "### Format", "### Example"]:
        assert section in p
    assert mock_llm(p) == mock_llm(p) and mock_llm(p).endswith("[P02]")
    for q in ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees", "How do I invest in mutual funds?"]:
        assert answer(q) == NO_POLICY


# ------------------------------------------------------------------ Part E
@pytest.mark.parametrize("oid,delay,inr", [("ORD000266", 104, 100), ("ORD000047", 58, 50), ("ORD000009", 30, 50),
                                            ("ORD000001", 29, 0), ("ORD000002", 8, 0)])
def test_delay_compensation(oid, delay, inr):
    from src.tools import check_delay_compensation
    r = check_delay_compensation(oid)
    assert (r["delay_min"], r["compensation_inr"], r["policy_id"]) == (delay, inr, "P01")


def test_tools_errors_do_not_raise():
    from src.tools import get_order_details, predict_refund_risk
    assert "error" in get_order_details("ORD00026") and "error" in get_order_details("ORD999999")
    assert "error" in predict_refund_risk("bad")


def test_agent_refusals_and_trace():
    from src.agent import run_agent
    from src.memory import Memory
    assert run_agent("Where is ORD00026?", Memory())["tools_called"] == []
    assert run_agent("   ", Memory())["tools_called"] == []
    assert run_agent("ORD999999 never reached me", Memory())["tools_called"] == ["get_order_details"]
    r = run_agent("How long does a card refund take?", Memory())
    assert r["answer"].endswith("[P02]")
    assert all(set(t) >= {"thought", "action", "action_input", "observation"} for t in r["trace"])


# ------------------------------------------------------------------ Part F
def test_api_rejects_invalid_payloads():
    from fastapi.testclient import TestClient
    from app import app
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "ok"
        assert c.post("/triage", json={"text": "   "}).status_code == 422
        assert c.post("/ask", json={"message": "hi"}).status_code == 422
        assert c.post("/predict-risk", json={"customer_id": "C0001"}).status_code == 422
        assert c.post("/triage", json={"text": "my food is late"}).json()["category"] == "late_delivery"
