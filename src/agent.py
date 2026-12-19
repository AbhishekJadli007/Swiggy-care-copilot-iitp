"""Part E: the care agent.

``run_agent(message, session)`` runs four stages in order:

1. Perceive - raw text, order IDs found by a regular expression, ticket
   category from ``classify_ticket`` (Part C).
2. Reason   - validate (non-empty message, well-formed order ID), then choose
   tools with the explicit RULES table below; the reasoning is a "Thought".
3. Act      - call the chosen tools (src/tools.py).
4. Observe  - put tool results, memory and policy chunks into build_prompt's
   Context and let mock_llm (Part D) write the answer.

``session`` is a ``Memory`` (src/memory.py); the API keeps one per session_id.
"""
from __future__ import annotations

import re

from src.llm import build_prompt, mock_llm
from src.memory import Memory
from src.text import classify_ticket
from src.tools import (check_delay_compensation, get_order_details, predict_refund_risk, search_policy,
                       validate_order_id)

# Anything that looks like an order reference, including malformed ones (ORD00026).
ORDER_TOKEN_RE = re.compile(r"\bORD\d+\b", re.IGNORECASE)
QUESTION_START = re.compile(r"^(how|what|when|where|why|which|who|can|could|do|does|is|are|will|would|should|may|any)\b", re.I)
LATENESS_RE = re.compile(r"\b(late|delay\w*|compensat\w*|credit|wait\w*|on time|eta)\b", re.I)
MEMORY_RE = re.compile(r"\b(remind me|what is my name|what's my name|which order did i|earlier|did i (ask|say|mention))\b", re.I)
GREETING_RE = re.compile(r"^\s*(hi|hello|hey|good (morning|afternoon|evening)|namaste)\b|\b(i am|i'm|my name is)\s+[A-Z]", re.I)
RECALL_RE = re.compile(r"\b(what did i (ask|say|mention)|asked earlier|asked before|i asked)\b", re.I)

# The rule table, documented verbatim in docs/agent_report.md. Order matters: the
# first matching refusal rule stops the run; the remaining rules are cumulative.
RULES = [
    ("R0", "greeting or self-introduction with no order ID and no question", "no tool; greet using key facts"),
    ("R1", "message empty or whitespace only", "refuse politely, call no tool"),
    ("R2", "message contains an order reference that is not ORD + exactly 6 digits", "refuse politely, call no tool"),
    ("R3", "well-formed order ID in the message", "get_order_details; if it returns an error (not found), refuse politely and call nothing else"),
    ("R4", "order ID in the message, or no ID but the message is about lateness/compensation (late, delay, compensation, credit, wait) and an order ID is remembered in key facts", "get_order_details + check_delay_compensation (whatever the class label)"),
    ("R5", "well-formed order ID in the message (order found)", "predict_refund_risk (result kept for the care team; flags orders for human review per P12)"),
    ("R6", "memory question (remind me / my name / which order / earlier / what did I ask)", "no tool; answer from memory: key facts, or vector-memory recall for 'what did I ask'"),
    ("R7", "not a memory question, and either a question (? or question word) or no order tool was used", "search_policy (class label picks this policy-question path)"),
]


def _is_question(text: str) -> bool:
    return "?" in text or bool(QUESTION_START.match(text.strip()))


def _refusal(reason: str, order_id: str | None = None) -> str:
    if reason == "empty":
        return "Sorry, I did not receive a message. Please tell me how I can help with your order."
    if reason == "malformed":
        return (f"Sorry, {order_id} is not a valid order ID. Order IDs are ORD followed by six digits, for example "
                f"ORD000123. Could you check it and send it again?")
    return (f"Sorry, I could not find order {order_id}. Please check the order ID in the app under Orders and "
            f"send it again, and I will be happy to help.")


def _compensation_chunk(c: dict) -> dict:
    if c["compensation_inr"] > 0:
        text = (f"Order {c['order_id']} was promised in {c['promised_eta_min']} minutes and delivered in "
                f"{c['actual_delivery_min']} minutes, a delay of {c['delay_min']} minutes. Under policy P01 you receive "
                f"a INR {c['compensation_inr']} wallet credit, added automatically within 24 hours.")
    else:
        text = (f"Order {c['order_id']} was promised in {c['promised_eta_min']} minutes and delivered in "
                f"{c['actual_delivery_min']} minutes, a delay of {max(c['delay_min'], 0)} minutes. That is below the "
                f"30-minute limit of policy P01, so no delay compensation (INR 0) applies.")
    return {"source": "P01", "kind": "tool", "text": text}


def run_agent(message: str, session: Memory | None = None) -> dict:
    """Run one agent turn. Returns answer, trace (thought/action/action_input/observation), and diagnostics."""
    session = session if session is not None else Memory()
    trace: list[dict] = []
    text = message if isinstance(message, str) else ""

    def call(tool, thought, arg):
        obs = tool(arg)
        trace.append({"thought": thought, "action": tool.__name__, "action_input": arg, "observation": obs})
        return obs

    def finish(answer: str, thought: str, rules: list[str], perceived: dict, recalled=None, refused=False) -> dict:
        if text.strip():
            session.add_ai_turn(answer)
        return {"answer": answer, "trace": trace, "thought": thought, "rules_fired": rules,
                "tools_called": [t["action"] for t in trace], "perceived": perceived, "refused": refused,
                "recalled": recalled or [], "memory": session.buffer_stats(), "key_facts": dict(session.key_facts)}

    # ---------------------------------------------------------------- perceive
    tokens = [t.upper() for t in ORDER_TOKEN_RE.findall(text)]
    perceived = {"text": text, "order_ids": tokens, "category": None, "category_confidence": None}

    # ----------------------------------------------------------------- reason
    if not text.strip():
        thought = "The message is empty, so there is nothing to act on. Refuse politely without calling any tool."
        return finish(_refusal("empty"), thought, ["R1"], perceived, refused=True)
    category, conf = classify_ticket(text)
    perceived.update(category=category, category_confidence=round(conf, 4))
    bad = [t for t in tokens if validate_order_id(t)]
    if bad:
        session.add_user_turn(text)
        thought = f"{bad[0]} is not ORD followed by six digits. Validate before acting: refuse and call no tool."
        return finish(_refusal("malformed", bad[0]), thought, ["R2"], perceived, refused=True)

    turn = session.add_user_turn(text)
    recalled = session.recall(text, k=2, exclude_turn=turn)
    rules: list[str] = []
    order_id = tokens[-1] if tokens else None
    remembered = None
    is_memory_q = bool(MEMORY_RE.search(text)) and not order_id
    if not order_id and not is_memory_q and LATENESS_RE.search(text):
        remembered = session.get_fact("last_order_id")
    target = order_id or remembered
    is_q = _is_question(text)

    thought_parts = [f"Category {category} ({conf:.2f})."]
    tool_chunks, policy_chunks = [], []

    # ------------------------------------------------------------------- act
    if target:
        why = f"order {order_id} is in the message" if order_id else f"the message is about lateness and I remember order {remembered}"
        if order_id:
            rules.append("R3")
        details = call(get_order_details, f"Look up the order because {why}.", target)
        if "error" in details:
            thought_parts.append(f"{target} was not found, so I stop and refuse politely without other tools.")
            return finish(_refusal("not_found", target), " ".join(thought_parts), rules, perceived, recalled, refused=True)
        rules.append("R4")
        comp = call(check_delay_compensation, "Apply policy P01 to the order's delay.", target)
        tool_chunks.append(_compensation_chunk(comp))
        thought_parts.append(f"Using order {target} ({'from the message' if order_id else 'from key facts'}): look up details and check P01 compensation.")
        if order_id:
            rules.append("R5")
            risk = call(predict_refund_risk, "Score refund risk so the care team can review risky orders (P12).", target)
            tool_chunks.append({"source": "P12", "kind": "tool",
                                "text": f"Internal: refund-risk probability {risk['risk_probability']:.3f} "
                                        f"({'at or above' if risk['is_high_risk'] else 'below'} threshold {risk['risk_threshold']}); "
                                        f"{'flag for human review before any automatic rejection.' if risk['is_high_risk'] else 'no flag.'}"})

    memory_chunks = []
    is_greeting = bool(GREETING_RE.search(text)) and not target and not is_q and not is_memory_q
    if is_greeting:
        rules.append("R0")
        name, city = session.get_fact("name"), session.get_fact("city")
        hello = f"Hello {name}" + (f" from {city}" if city else "") if name else "Hello"
        memory_chunks.append({"source": "MEMORY", "kind": "memory",
                              "text": f"{hello}, thanks for reaching out to Swiggy care. How can I help you with your order today?"})
        thought_parts.append("Greeting with no request yet: note the key facts and greet, no tool needed.")
    elif is_memory_q:
        rules.append("R6")
        if RECALL_RE.search(text) and recalled:
            r = recalled[0]
            memory_chunks.append({"source": "MEMORY", "kind": "memory",
                                  "text": f"In turn {r['turn']} you asked: \"{r['text']}\" (vector-memory recall, similarity {r['score']:.3f})."})
            thought_parts.append(f"Memory question about an earlier request: answer from vector-memory recall (turn {r['turn']}).")
        else:
            name, oid = session.get_fact("name"), session.get_fact("last_order_id")
            parts = []
            if oid:
                parts.append(f"the order you complained about is {oid}")
            if name:
                parts.append(f"your name is {name}")
            city = session.get_fact("city")
            fact_text = ("From your key facts: " + " and ".join(parts) + (f", from {city}." if city else ".")) if parts else \
                "I do not have that detail from this conversation yet."
            memory_chunks.append({"source": "MEMORY", "kind": "memory", "text": fact_text[0].upper() + fact_text[1:]})
            thought_parts.append("Memory question about the customer: answer from key facts.")

    if not is_memory_q and not is_greeting and (is_q or not tool_chunks):
        rules.append("R7")
        thought_parts.append("This is a policy question, so search the handbook.")
        res = call(search_policy, "Find the policy that answers the question.", text)
        policy_chunks = [{"source": r["policy_id"], "kind": "policy", "text": r["text"], "score": r["score"]}
                         for r in res.get("results", [])]
        from src.llm import MIN_SCORE
        if policy_chunks and policy_chunks[0]["score"] < MIN_SCORE:
            thought_parts.append(f"Top policy score {policy_chunks[0]['score']:.3f} is below MIN_SCORE {MIN_SCORE}: context insufficient.")
            policy_chunks = []

    # ---------------------------------------------------------------- observe
    # Context order: the chunk that answers comes first (memory answer, else tool result, else policy);
    # key facts and recalled turns are always included after it.
    if memory_chunks:
        context = memory_chunks + tool_chunks + policy_chunks
    elif tool_chunks:
        context = tool_chunks + policy_chunks
    else:
        context = policy_chunks
    if context:   # always add key facts and recalled turns (never first unless it is a memory question)
        context.append({"source": "MEMORY", "kind": "memory", "text": session.facts_text()})
        context += [{"source": "MEMORY", "kind": "memory", "text": f"Recalled turn {r['turn']} (similarity {r['score']:.3f}): {r['text']}"}
                    for r in recalled]
    prompt = build_prompt(text, context, session.history_for_prompt())
    answer = mock_llm(prompt)
    thought = " ".join(thought_parts)
    out = finish(answer, thought, rules, perceived, recalled)
    out["prompt"] = prompt
    return out


if __name__ == "__main__":
    s = Memory()
    for m in ["Hi, I am Aarav from Pune.", "My order ORD000266 was very late.", "Will I get any compensation for it?"]:
        r = run_agent(m, s)
        print(m, "->", r["answer"], r["tools_called"])
