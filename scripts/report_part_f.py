"""Start the API on localhost, send real requests, time batch vs real-time
prediction, and write docs/api_log.md.

Run from the repository root:  python scripts/report_part_f.py
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx
import numpy as np
import pandas as pd

from src.data import CLEAN_ORDERS, PROCESSED_DIR, ROOT, load_clean_orders
from src.reporting import code_block, md_table

HOST, PORT = "127.0.0.1", 8000
START_CMD = f"uvicorn app:app --host {HOST} --port {PORT}"
BASE = f"http://{HOST}:{PORT}"


def order_payload(order_id: str) -> dict:
    row = load_clean_orders().set_index("order_id").loc[order_id]
    d = {"order_id": order_id, **{k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}}
    d.pop("refund_requested")
    d["order_date"] = row["order_date"].date().isoformat()
    d["is_high_value_order"] = bool(row["is_high_value_order"])
    return d


def wait_for_server(proc, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError("server exited early")
        try:
            if httpx.get(f"{BASE}/health", timeout=2).status_code == 200:
                return time.time() - t0
        except httpx.HTTPError:
            time.sleep(0.5)
    raise TimeoutError("server did not start")


def call(client, method, path, payload=None) -> dict:
    t0 = time.perf_counter()
    r = client.request(method, f"{BASE}{path}", json=payload)
    ms = (time.perf_counter() - t0) * 1000
    return {"method": method, "path": path, "request": payload, "status": r.status_code, "response": r.json(),
            "client_ms": ms, "server_ms": float(r.headers.get("X-Process-Time-Ms", "nan"))}


def timing_section() -> dict:
    from src.predict import predict_batch, predict_one, predict_proba_frame
    clean = load_clean_orders()
    rows = [r.drop(labels=["refund_requested"]).to_dict() for _, r in clean.iterrows()]
    predict_one(rows[0])                                      # warm-up (loads model, mapping)
    t0 = time.perf_counter()
    ones = [predict_one(rows[i]) for i in range(100)]
    one_total = time.perf_counter() - t0
    t0 = time.perf_counter()
    batch = predict_batch(CLEAN_ORDERS, PROCESSED_DIR / "risk_scores.csv")
    batch_total = time.perf_counter() - t0

    # agreement: 20 orders, in-memory batch probabilities vs predict_one
    idx = np.random.default_rng(42).choice(len(clean), 20, replace=False)
    in_mem = batch["risk_probability"].to_numpy()[idx]
    single = np.array([predict_one(rows[i]) for i in idx])
    csv = pd.read_csv(PROCESSED_DIR / "risk_scores.csv")["risk_probability"].to_numpy()[idx]
    return {"one_avg_ms": one_total / 100 * 1000, "one_total_s": one_total, "batch_total_s": batch_total,
            "batch_per_order_ms": batch_total / len(clean) * 1000, "n": len(clean),
            "max_diff_mem": float(np.abs(in_mem - single).max()), "max_diff_csv": float(np.abs(csv - single).max()),
            "flagged": int(batch["is_risky"].sum()), "first100_match": float(np.abs(np.array(ones) - batch["risk_probability"].to_numpy()[:100]).max())}


def fmt_call(c: dict) -> str:
    req = "" if c["request"] is None else code_block(json.dumps(c["request"], indent=2), "json")
    return (f"**{c['method']} {c['path']}** → HTTP {c['status']}, client round trip **{c['client_ms']:.1f} ms** "
            f"(server processing {c['server_ms']:.1f} ms)\n\nRequest:\n\n{req or '(no body)'}\n\nResponse:\n\n"
            f"{code_block(json.dumps(c['response'], indent=2, ensure_ascii=False), 'json')}\n")


def main() -> None:
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen(START_CMD.split(), cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        startup_s = wait_for_server(proc)
        calls = {"health": [], "predict": [], "triage": [], "ask": []}
        with httpx.Client(timeout=120) as c:
            calls["health"].append(call(c, "GET", "/health"))

            new_order = {**order_payload("ORD000047"), "order_id": "NEW-0001", "customer_id": "C9999",
                         "restaurant_rating": None, "customer_age": None}
            new_order.pop("is_high_value_order")
            bad_order = {**order_payload("ORD000002"), "payment_mode": "Bitcoin", "items_count": 0}
            bad_order.pop("customer_id")
            calls["predict"] += [call(c, "POST", "/predict-risk", order_payload("ORD000266")),
                                 call(c, "POST", "/predict-risk", order_payload("ORD000002")),
                                 call(c, "POST", "/predict-risk", new_order),
                                 call(c, "POST", "/predict-risk", bad_order)]

            calls["triage"] += [call(c, "POST", "/triage", {"text": "my order has not arrived and it is late"}),
                                call(c, "POST", "/triage", {"text": "Money got debited twice but the app says payment failed!!! @support"}),
                                call(c, "POST", "/triage", {"text": "found a hair in my biryani, disgusting"}),
                                call(c, "POST", "/triage", {"text": "   "})]

            calls["ask"] += [call(c, "POST", "/ask", {"message": "Hi, I am Meera from Jaipur. My order ORD000047 arrived late", "session_id": "demo-1"}),
                             call(c, "POST", "/ask", {"message": "Will I get any compensation for it?", "session_id": "demo-1"}),
                             call(c, "POST", "/ask", {"message": "Can I pay cash for a 3000 rupee order?", "session_id": "demo-1"}),
                             call(c, "POST", "/ask", {"message": "Where is ORD00026?", "session_id": "demo-2"}),
                             call(c, "POST", "/ask", {"message": "How long does a card refund take?"})]
            calls["health"].append(call(c, "GET", "/health"))
    finally:
        proc.terminate()
        try:
            out, _ = proc.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
    server_log = "\n".join(l for l in out.splitlines() if "Uvicorn running" in l or "Application startup" in l or '"POST' in l or '"GET' in l)

    tm = timing_section()
    summary = pd.DataFrame([{"endpoint": f"{c['method']} {c['path']}", "case": i + 1, "HTTP": c["status"],
                             "client ms": c["client_ms"], "server ms": c["server_ms"]}
                            for k in ["predict", "triage", "ask"] for i, c in enumerate(calls[k])])
    timing = pd.DataFrame([
        {"mode": "real-time: predict_one", "orders": 100, "total time (s)": tm["one_total_s"], "per order (ms)": tm["one_avg_ms"]},
        {"mode": "batch: predict_batch (whole file, incl. CSV read/write)", "orders": tm["n"], "total time (s)": tm["batch_total_s"], "per order (ms)": tm["batch_per_order_ms"]},
    ]).set_index("mode")

    text = f"""# API log (Part F)

Generated by `python scripts/report_part_f.py`, which starts the server, sends every request below and records the
responses exactly as returned. Machine: {platform.system()} {platform.machine()}, Python {platform.python_version()}, CPU only.

## Starting the server

From the repository root (localhost only, nothing is deployed):

{code_block(START_CMD, 'bash')}

The server was ready after {startup_s:.1f} s (it warms up the refund model, the ticket classifier, the embedding model
and the agent at start-up). Interactive docs: `/docs` on the same host and port. Server log lines:

{code_block(server_log, 'text')}

Times below: *client round trip* measured with `time.perf_counter()` around each `httpx` call, and *server processing*
from the `X-Process-Time-Ms` header that the app's middleware adds.

## Summary of calls

{md_table(summary, digits=1, index=False)}

## GET /health

{fmt_call(calls['health'][0])}

## POST /predict-risk

Case 1: order ORD000266 (104-minute delay). Case 2: order ORD000002 (8-minute delay). Case 3: a new order from an
unseen customer `C9999` with missing rating and age: the API fills them with the Part A medians, derives
`is_high_value_order` from the saved IQR fence and assigns the segment with the saved K-Means model. Case 4 is
**invalid** (missing `customer_id`, unknown `payment_mode`, `items_count` 0) and is rejected with HTTP 422.

{''.join(fmt_call(x) for x in calls['predict'])}
## POST /triage

Cases 1-3 are valid; case 4 is **invalid** (blank text) and is rejected with HTTP 422.

{''.join(fmt_call(x) for x in calls['triage'])}
## POST /ask

Cases 1-3 share `session_id = demo-1`, so the agent remembers the order from case 1 when case 2 asks about
compensation without an ID. Case 4 is a valid payload with a malformed order ID: the agent refuses politely with no
tool call. Case 5 is an **invalid payload** (no `session_id`) and is rejected with HTTP 422.

{''.join(fmt_call(x) for x in calls['ask'])}
After these calls `/health` reports:

{code_block(json.dumps(calls['health'][1]['response'], indent=2), 'json')}

## Batch versus real-time prediction (`src/predict.py`)

Measured in-process on the same machine (model and lookup tables already loaded):

{md_table(timing, digits=3)}

* Average `predict_one` time over 100 calls: **{tm['one_avg_ms']:.2f} ms** per order.
* One `predict_batch` call over all **{tm['n']:,}** orders: **{tm['batch_total_s']:.3f} s** in total, **{tm['batch_per_order_ms']:.4f} ms** per order,
  about {tm['one_avg_ms'] / tm['batch_per_order_ms']:.0f} times cheaper per order. It wrote `data/processed/risk_scores.csv`
  and flagged {tm['flagged']} orders at `RISK_THRESHOLD`.
* Agreement on 20 random orders: largest |batch in-memory − predict_one| = **{tm['max_diff_mem']:.1e}** (required ≤ 1e-9);
  largest |re-read CSV − predict_one| = **{tm['max_diff_csv']:.1e}** (required ≤ 1e-6). For the first 100 orders the
  difference is {tm['first100_match']:.1e}.

Which mode for which care use case: **batch** suits the nightly or hourly list of delivered orders that care should
check proactively before the customer complains, where thousands of orders are scored together and per-order cost
matters more than latency. **Real-time** (`predict_one`, `/predict-risk`) suits a live chat or a ticket that arrives
now: the agent needs one order's risk within milliseconds to decide whether to flag it for human review (P12). Ticket
routing (`/triage`) and policy answers (`/ask`) are inherently real-time, because a customer is waiting.
"""
    (ROOT / "docs" / "api_log.md").write_text(text, encoding="utf-8")
    print("wrote docs/api_log.md")
    print(summary.to_string())
    print(tm)


if __name__ == "__main__":
    main()
