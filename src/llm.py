"""Part D: prompt builder, deterministic mock LLM and grounded ``answer``.

No network service is ever called. ``mock_llm`` reads only the prompt string
it is given: it parses the Context section and builds the answer from the
first context chunk, ending with that chunk's source tag ([P05], [MEMORY]).
"""
from __future__ import annotations

import re
from pathlib import Path

from src.data import ROOT
from src.rag import SECTION_STORE, retrieve
from src.text import preprocess

SYSTEM_PROMPT_MD = ROOT / "prompts" / "system_prompt.md"
NO_POLICY = "No policy found for this question."
INSUFFICIENT = "INSUFFICIENT_CONTEXT"
MAX_WORDS = 80
TOP_K = 3

# Minimum cosine similarity of the top-1 policy chunk for the context to count
# as sufficient. Chosen on a separate calibration set (CALIBRATION_* below, not
# the 15 evaluation questions) as the midpoint of the score gap that gives the
# fewest calibration errors; see docs/rag_report.md section 5 and choose_min_score().
MIN_SCORE = 0.23

# Calibration queries used only to choose MIN_SCORE (disjoint from the evaluation questions).
CALIBRATION_IN_SCOPE = [
    "My delivery came 70 minutes late, is there a credit?",
    "When will my card refund show up?",
    "My order came without the dessert I paid for",
    "The curry was spilled all over the bag",
    "Bank charged me but the app says order failed",
    "Is there a limit on cash payment?",
    "Can I cancel after the restaurant accepted my order?",
    "My coupon code is not working at checkout",
    "My account got locked after too many login attempts",
    "The app shows a blank screen",
    "What benefits do Gold members get?",
    "My complaint has not been resolved for two days",
]
CALIBRATION_OUT_OF_SCOPE = [
    "Who won the cricket world cup?",
    "What is the weather in Mumbai tomorrow?",
    "Give me a recipe for chocolate cake",
    "Which smartphone has the best camera?",
    "How do I file my income tax return?",
    "Translate hello into French",
    "What is the tallest mountain in the world?",
    "Suggest a good movie to watch tonight",
    "How do I renew my passport?",
    "What is the price of gold today?",
    "Write a poem about the sea",
    "How many planets are in the solar system?",
]


def choose_min_score() -> dict:
    """Evidence for MIN_SCORE: top-1 scores of the calibration queries and the
    threshold (midpoint between adjacent sorted scores) with the fewest errors."""
    ins = [retrieve(q, 1)[0]["score"] for q in CALIBRATION_IN_SCOPE]
    outs = [retrieve(q, 1)[0]["score"] for q in CALIBRATION_OUT_OF_SCOPE]
    allv = sorted(ins + outs)
    best = None
    for lo, hi in zip(allv, allv[1:]):
        t = (lo + hi) / 2
        errors = sum(s < t for s in ins) + sum(s >= t for s in outs)
        if best is None or errors < best["errors"] or (errors == best["errors"] and hi - lo > best["gap"]):
            best = {"threshold": t, "errors": errors, "gap": hi - lo, "between": (lo, hi)}
    return {"in_scope": list(zip(CALIBRATION_IN_SCOPE, ins)), "out_of_scope": list(zip(CALIBRATION_OUT_OF_SCOPE, outs)),
            "best": best}


def static_prompt() -> str:
    """The static part of the prompt (Goal, Constraint, Format, Example)."""
    return SYSTEM_PROMPT_MD.read_text(encoding="utf-8")


def _section(md: str, name: str) -> str:
    m = re.search(rf"^### {name}\n(.*?)(?=^### |\Z)", md, flags=re.S | re.M)
    return m.group(1).strip() if m else ""


def _flat(s: str) -> str:
    return " ".join(str(s).split())


def format_chunk(chunk: dict) -> str:
    """One Context line: [TAG] (kind) text."""
    tag = chunk.get("source") or chunk.get("policy_id") or chunk.get("chunk_id")
    kind = chunk.get("kind", "policy")
    return f"[{tag}] ({kind}) {_flat(chunk['text'])}"


def format_history(history) -> str:
    if not history:
        return "(no earlier turns)"
    if isinstance(history, str):
        return history.strip() or "(no earlier turns)"
    return "\n".join(f"{h['role']}: {_flat(h['text'])}" for h in history)


def build_prompt(query: str, chunks: list[dict], history=None) -> str:
    """Assemble the full prompt with labelled sections.

    Sections: Goal, Context (each chunk prefixed by its source tag: a policy ID,
    [MEMORY], or the policy ID a tool result is based on), Conversation history,
    Question, Constraint, Format, Example. An empty ``chunks`` list marks the
    context as INSUFFICIENT_CONTEXT.
    """
    st = static_prompt()
    context = "\n".join(format_chunk(c) for c in chunks) if chunks else INSUFFICIENT
    return (f"### Goal\n{_section(st, 'Goal')}\n\n"
            f"### Context\n{context}\n\n"
            f"### Conversation history\n{format_history(history)}\n\n"
            f"### Question\n{_flat(query)}\n\n"
            f"### Constraint\n{_section(st, 'Constraint')}\n\n"
            f"### Format\n{_section(st, 'Format')}\n\n"
            f"### Example\n{_section(st, 'Example')}\n")


CHUNK_LINE = re.compile(r"^\[(?P<tag>[A-Za-z0-9_]+)\] \((?P<kind>[a-z_ ]+)\) (?P<text>.+)$")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _truncate(words_text: str, tag: str) -> str:
    words = words_text.split()
    budget = MAX_WORDS - 1                       # the tag counts as a word
    if len(words) > budget:
        words_text = " ".join(words[:budget - 1]).rstrip(",;") + " ..."
    return f"{words_text} [{tag}]"


def mock_llm(prompt: str) -> str:
    """Deterministic stand-in for an LLM.

    * Context marked INSUFFICIENT_CONTEXT (or empty) -> exactly NO_POLICY.
    * Otherwise only the FIRST context chunk is used. For a handbook policy
      chunk, the two sentences that share the most stemmed words with the
      Question are kept, in handbook order (ties go to the earlier sentence). Tool and memory chunks are already written as answers and are
      used whole. The answer is capped under 80 words and ends with the chunk's
      source tag in square brackets.
    """
    context = _section(prompt, "Context")
    question = _section(prompt, "Question")
    if not context or context.startswith(INSUFFICIENT):
        return NO_POLICY
    first = next((m for m in (CHUNK_LINE.match(l.strip()) for l in context.splitlines()) if m), None)
    if first is None:
        return NO_POLICY
    tag, kind, text = first.group("tag"), first.group("kind"), first.group("text").strip()

    if kind != "policy":
        return _truncate(text, tag)

    title_m = re.match(r"^(P\d{2}) - ([^.]+)\.\s*(.*)$", text)
    title, body = (title_m.group(2), title_m.group(3)) if title_m else ("", text)
    sentences = [s for s in SENTENCE_SPLIT.split(body) if s]
    q = set(preprocess(question))
    scores = [len(q & set(preprocess(s))) for s in sentences]
    ranked = sorted(range(len(sentences)), key=lambda i: (-scores[i], i))
    keep = sorted(ranked[:2])
    answer = " ".join(sentences[i] for i in keep)
    lead = f"According to our {title} policy: " if title else ""
    return _truncate(lead + answer, tag)


def answer_details(query: str, history=None, k: int = TOP_K, min_score: float = MIN_SCORE) -> dict:
    """Retrieve, decide sufficiency with MIN_SCORE, build the prompt and call mock_llm."""
    if not str(query).strip():
        return {"answer": NO_POLICY, "results": [], "top_score": 0.0, "sufficient": False, "prompt": ""}
    results = retrieve(query, k=k, store=SECTION_STORE)
    top = results[0]["score"] if results else 0.0
    sufficient = top >= min_score
    chunks = [{**r, "source": r["policy_id"], "kind": "policy"} for r in results] if sufficient else []
    prompt = build_prompt(query, chunks, history)
    return {"answer": mock_llm(prompt), "results": results, "top_score": top, "sufficient": sufficient,
            "prompt": prompt, "cited": (re.findall(r"\[(\w+)\]$", mock_llm(prompt)) or [None])[0]}


def answer(query: str, history=None) -> str:
    """Grounded answer to a policy question (string)."""
    return answer_details(query, history)["answer"]


if __name__ == "__main__":
    for q in ["How long does a card refund take?", "What is the capital of Australia?"]:
        print(q, "->", answer(q))
