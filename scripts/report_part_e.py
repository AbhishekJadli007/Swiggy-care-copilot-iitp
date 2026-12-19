"""Run the Part E scripted session and scenarios and write docs/agent_report.md.

Run from the repository root:  python scripts/report_part_e.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.agent import RULES, run_agent
from src.data import ROOT
from src.memory import MAX_CONTEXT_TOKENS, Memory
from src.reporting import code_block, md_records, md_table

SESSION = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]

# (message, expected delay, expected INR, expected tools rule, expected policy)
SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get?", 104, 100, "P01"),
    ("Order ORD000047 arrived late", 58, 50, "P01"),
    ("ORD000009 reached after a long wait", 30, 50, "P01"),
    ("ORD000001 was a bit late", 29, 0, None),
    ("ORD000002 was fine, just checking the status", 8, 0, None),
    ("ORD999999 never reached me", None, None, "not_found"),
    ("Where is ORD00026?", None, None, "malformed"),
    ("How long does a card refund take?", None, None, "P02"),
]


def comp_obs(trace):
    for t in trace:
        if t["action"] == "check_delay_compensation":
            return t["observation"]
    return {}


def main() -> None:
    # ---------------------------------------------------------- scripted session
    mem = Memory()
    rows, details = [], []
    for i, msg in enumerate(SESSION, 1):
        r = run_agent(msg, mem)
        st = r["memory"]
        rows.append({"turn": i, "user": msg, "answer": r["answer"], "tools called": ", ".join(r["tools_called"]) or "none",
                     "rules": ", ".join(r["rules_fired"]), "buffer view tokens": st["view_tokens"],
                     "older turns dropped from view": f"yes ({st['dropped_from_view']} of {st['buffer_turns']} entries)" if st["dropped_from_view"] else "no",
                     "recalled turns (similarity)": "; ".join(f"t{x['turn']} ({x['score']:.3f})" for x in r["recalled"]) or "none"})
        details.append(r)
        assert st["view_tokens"] <= MAX_CONTEXT_TOKENS
    t3, t11, t12 = details[2], details[10], details[11]
    checks = {
        "turn 3 states delay 104 and INR 100 for ORD000266": all(s in t3["answer"] for s in ["104 minutes", "INR 100", "ORD000266"]),
        "turn 11 names ORD000266 and Aarav": "ORD000266" in t11["answer"] and "Aarav" in t11["answer"],
        "older turns dropped from the buffer view by turn 11": t11["memory"]["dropped_from_view"] > 0,
        "turn 12 recalls turn 6 (registered mobile number)": "turn 6" in t12["answer"] and "mobile number" in t12["answer"],
        "buffer view never exceeds 150 tokens": max(d["memory"]["view_tokens"] for d in details) <= MAX_CONTEXT_TOKENS,
    }
    recall12 = t12["recalled"][0]

    # --------------------------------------------------------------- scenarios
    srows = []
    for i, (msg, delay, inr, exp) in enumerate(SCENARIOS, 1):
        r = run_agent(msg, Memory())
        c = comp_obs(r["trace"])
        if exp == "not_found":
            ok = r["tools_called"] == ["get_order_details"] and "error" in r["trace"][0]["observation"] and r["refused"]
            expected = "not found: only get_order_details, then polite refusal"
        elif exp == "malformed":
            ok = r["tools_called"] == [] and r["refused"]
            expected = "malformed ID rejected, no tool called"
        elif exp == "P02":
            ok = "search_policy" in r["tools_called"] and r["answer"].endswith("[P02]") and not any(t.startswith(("get_order", "check_")) for t in r["tools_called"])
            expected = "no order ID, search_policy, cites P02"
        else:
            ok = c.get("delay_min") == delay and c.get("compensation_inr") == inr and (exp is None or c.get("policy_id") == exp)
            expected = f"delay {delay}, INR {inr}" + (f", policy {exp}" if exp else "")
        srows.append({"#": i, "message": msg, "tools called": ", ".join(r["tools_called"]) or "none (no tool)",
                      "delay (min)": c.get("delay_min", "–"), "compensation (INR)": c.get("compensation_inr", "–"),
                      "answer": r["answer"], "expected": expected, "matches": "yes" if ok else "NO"})

    # ------------------------------------------------------------- validation
    vrows = []
    for label, msg in [("malformed order ID", "Where is ORD00026?"), ("empty / whitespace message", "   "),
                       ("well-formed but unknown order ID", "ORD999999 never reached me")]:
        r = run_agent(msg, Memory())
        vrows.append({"case": label, "message": repr(msg), "tools called": ", ".join(r["tools_called"]) or "none",
                      "answer": r["answer"]})
    example_trace = run_agent("ORD000266 was delivered so late, what do I get?", Memory())

    rule_tbl = pd.DataFrame(RULES, columns=["rule", "condition", "action"])
    text = f"""# Agent report (Part E)

Generated by `python scripts/report_part_e.py`. All answers are written by the deterministic `mock_llm`
(Part D) from the Context the agent builds; nothing calls a network service.

## 1. Tools (`src/tools.py`)

| tool | returns | errors |
|---|---|---|
| `get_order_details(order_id)` | order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min, order_value_inr, membership_level (from `data/processed/orders_clean.csv`) | `{{"error": ...}}` if the ID is not `ORD` + exactly six digits, or not found |
| `check_delay_compensation(order_id)` | order_id, promised/actual minutes, delay_min, compensation_inr (P01: >= 60 min → INR 100, >= 30 min → INR 50, else INR 0), policy_id "P01" | passes the lookup error through |
| `predict_refund_risk(order_id)` | risk_probability from `models/model_v2.pkl` (features built by the Part A functions via `predict_one`), risk_threshold, is_high_risk, model_version | error dict for malformed/unknown IDs |
| `search_policy(query)` | top-3 policy sections from Part D `retrieve` (policy_id, text, score) | error dict for an empty query |

## 2. The agent loop and the rule table (`src/agent.py`)

`run_agent(message, session)`:

1. **Perceive**: the raw text, every order reference found by `\\bORD\\d+\\b` (so malformed IDs are seen too), and the
   ticket category and confidence from `classify_ticket` (Part C, MiniLM + MLP).
2. **Reason**: validate before acting, then pick tools with the rule table below. The reasoning is kept as a `thought`
   string on the result and on every trace entry.
3. **Act**: call the chosen tools; every call is logged as `{{thought, action, action_input, observation}}`.
4. **Observe**: tool results, policy chunks and memory become Context chunks for `build_prompt`; the chunk that
   answers the message goes first (memory answer, else the P01 compensation result, else the top policy); key facts
   and the two recalled turns are always appended, tagged `[MEMORY]`, and the buffer view goes in the Conversation
   history section. `mock_llm` answers from the first chunk.

{md_table(rule_tbl, index=False)}

The class label only selects the policy-question path (R7): any well-formed order ID in the message triggers
`get_order_details` and `check_delay_compensation` whatever the class (R3-R4), and a remembered order ID is used when
the message is about lateness or compensation (turn 3 below). The example trace shows why this matters: the
classifier labels scenario 1 as `{example_trace['perceived']['category']}` (confidence {example_trace['perceived']['category_confidence']}), yet the order ID
still triggers the order tools and the correct P01 answer. Policy chunks below `MIN_SCORE` are dropped, so an
off-topic question still gets `No policy found for this question.`

Example trace (scenario 1):

{code_block(json.dumps({'thought': example_trace['thought'], 'rules_fired': example_trace['rules_fired'], 'trace': example_trace['trace']}, indent=2, default=str), 'json')}

## 3. Validation behaviour (polite refusals)

{md_records(vrows)}

The malformed ID and the empty message are refused before any tool runs. The unknown ID makes exactly one
`get_order_details` call, which returns `{{"error": "Order ORD999999 was not found."}}`, and the agent refuses without
calling anything else.

## 4. Memory (`src/memory.py`)

* **Conversation buffer**: every turn as `{{"role": "user" | "AI", "text", "turn"}}`.
* **Key facts**: dict updated each user turn: `name` ("I am X" / "My name is X"), `city` ("from X"), `last_order_id`;
  all reads use `.get(key, default)`.
* **Vector memory**: each user turn embedded with all-MiniLM-L6-v2 and stored with its turn number;
  `recall(query, k=2)` returns the most similar earlier turns by `cosine_sim`.
* **Context-window guard**: `MAX_CONTEXT_TOKENS = {MAX_CONTEXT_TOKENS}` (tokens ≈ whitespace-separated words);
  `history_for_prompt()` returns the most recent buffer entries that fit. Dropped entries stay in the buffer, the
  vector memory and the key facts.

## 5. Scripted 12-turn session (one session)

{md_records(rows)}

Checks:

{md_table(pd.Series(checks, name="passed").to_frame(), index_name="requirement")}

Which memory component supplied each answer:

* **Turn 3** ("Will I get any compensation for it?") has no order ID. Rule R4 took `last_order_id = ORD000266` from the
  **key facts** (set in turn 2), called `get_order_details` and `check_delay_compensation`, and the answer states
  the 104-minute delay and INR 100 credit.
* **Turn 11** is answered from the **key facts** (`name = Aarav`, `city = Pune`, `last_order_id = ORD000266`). By then
  the buffer view holds only the last {t11['memory']['view_turns']} of {t11['memory']['buffer_turns']} buffer entries
  ({t11['memory']['view_tokens']} tokens), so turns 1 and 2, where those facts were said, are no longer in the
  prompt's history. The facts survive anyway.
* **Turn 12** is answered from **vector-memory recall**: the top recalled turn is **turn {recall12['turn']}**
  ("{recall12['text']}") with cosine similarity **{recall12['score']:.3f}**. That turn is also outside the buffer view.

## 6. Scenario evaluation (fresh session each)

{md_records(srows)}

**{sum(r['matches'] == 'yes' for r in srows)} of {len(srows)} scenarios match**, including both P01 boundary cases (delay
30 → INR 50, delay 29 → INR 0). Rule R5 also scores refund risk for every found order; that result goes to the care
team (Context chunk tagged P12), not into the customer's answer.

## 7. Single agent or several

I built a single agent because the job is one short, linear loop: classify, look up at most one order, apply one
policy and answer. All four tools are cheap and deterministic, they share one memory, and a fixed rule table keeps every
decision explainable and testable (as the scenario table shows). Splitting it would add hand-off messages and failure
points without adding capability. I would split it when the work becomes truly separate: for example (1) a **Triage
agent** that classifies the message and extracts the order ID and customer facts, handing on `{{category, order_id,
facts}}`; (2) an **Order and compensation agent** that owns the order tools and policy P01, handing on the
compensation decision and refund-risk flag; (3) a **Policy agent** that owns retrieval and returns cited policy
chunks; and (4) a **Response and escalation agent** that writes the final grounded reply and applies P12 (human review
of high-risk orders). That split pays off once the tools are slow or costly, different teams own them, or some steps
need a human approval queue while the rest stays automatic.
"""
    (ROOT / "docs" / "agent_report.md").write_text(text, encoding="utf-8")
    print("wrote docs/agent_report.md", checks, sum(r["matches"] == "yes" for r in srows), "/ 8 scenarios")


if __name__ == "__main__":
    main()
