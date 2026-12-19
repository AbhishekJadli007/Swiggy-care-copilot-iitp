"""Part D: chunking, embeddings, a plain-file vector store and retrieval over
data/raw/policies.md, plus a keyword baseline and the retrieval evaluation.

The agent (Part E, tool search_policy) and the /ask endpoint (Part F) call
``retrieve``. Run ``python -m src.rag`` to rebuild the stores; the report is
written by ``python -m src.llm`` (which also needs the mock LLM).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.data import POLICIES, PROCESSED_DIR
from src.text import STOP_WORDS, clean_text, embed

FIXED_CHUNK_SIZE = 200
SECTION_STORE = PROCESSED_DIR / "policy_store_sections.jsonl"
FIXED_STORE = PROCESSED_DIR / "policy_store_fixed.jsonl"
SECTION_RE = re.compile(r"^## (P\d{2}) - (.+)$", re.MULTILINE)


def load_handbook(path: str | Path = POLICIES) -> str:
    return Path(path).read_text(encoding="utf-8")


# ------------------------------------------------------------- chunkers
def section_chunks(text: str | None = None) -> list[dict]:
    """One chunk per policy section (P01..P12).

    Each chunk: chunk_id (= policy ID), policy_id, title, text ("P05 - Title. body"),
    and start/end character offsets of the section in the handbook.
    """
    text = load_handbook() if text is None else text
    heads = list(SECTION_RE.finditer(text))
    chunks = []
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        body = text[m.end():end].strip()
        chunks.append({"chunk_id": m.group(1), "policy_id": m.group(1), "title": m.group(2).strip(),
                       "text": f"{m.group(1)} - {m.group(2).strip()}. {' '.join(body.split())}",
                       "start": m.start(), "end": end})
    return chunks


def fixed_chunks(text: str | None = None, size: int = FIXED_CHUNK_SIZE) -> list[dict]:
    """Cut the whole handbook into consecutive chunks of ``size`` characters.

    Each chunk records its offsets and the policy section(s) it overlaps, so a
    retrieved fixed chunk can be scored as correct (overlap) and cited.
    """
    text = load_handbook() if text is None else text
    spans = [(c["policy_id"], c["start"], c["end"]) for c in section_chunks(text)]
    chunks = []
    for n, start in enumerate(range(0, len(text), size)):
        end = min(start + size, len(text))
        overlaps = [pid for pid, s, e in spans if start < e and end > s]
        chunks.append({"chunk_id": f"F{n:03d}", "text": text[start:end], "start": start, "end": end,
                       "policies": overlaps, "policy_id": overlaps[0] if overlaps else "HANDBOOK"})
    return chunks


# ---------------------------------------------------------- similarity
def cosine_sim(a, b) -> float:
    """Cosine similarity from the dot product and the vector magnitudes."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    na, nb = np.sqrt(np.dot(a, a)), np.sqrt(np.dot(b, b))
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def verify_cosine(vectors: np.ndarray, n_pairs: int = 30, seed: int = 42) -> dict:
    """Compare cosine_sim with sklearn's cosine_similarity on random pairs."""
    from sklearn.metrics.pairwise import cosine_similarity
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_pairs):
        i, j = rng.choice(len(vectors), size=2, replace=False)
        ours = cosine_sim(vectors[i], vectors[j])
        ref = float(cosine_similarity(vectors[i:i + 1], vectors[j:j + 1])[0, 0])
        diffs.append(abs(ours - ref))
    assert max(diffs) < 1e-6, f"cosine_sim differs from sklearn by {max(diffs)}"
    return {"pairs": n_pairs, "max_abs_diff": max(diffs)}


# --------------------------------------------------------------- stores
def build_store(chunks: list[dict], path: str | Path) -> list[dict]:
    """Embed chunks and persist them as JSON lines: chunk_id, policy_id, text, vector (+ offsets)."""
    vecs = embed([c["text"] for c in chunks])
    assert vecs.shape == (len(chunks), 384)
    entries = []
    with open(path, "w", encoding="utf-8") as f:
        for c, v in zip(chunks, vecs):
            e = {**c, "vector": [round(float(x), 7) for x in v]}
            entries.append(e)
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    return entries


def build_stores() -> dict:
    return {"sections": build_store(section_chunks(), SECTION_STORE),
            "fixed": build_store(fixed_chunks(), FIXED_STORE)}


@lru_cache(maxsize=4)
def load_store(path: str | Path = SECTION_STORE) -> tuple[dict, ...]:
    """Read a JSONL store (vectors as numpy arrays). Cached; returned as a tuple."""
    path = Path(path)
    if not path.exists():
        build_stores()
    entries = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            e["vector"] = np.asarray(e["vector"], dtype=np.float64)
            entries.append(e)
    return tuple(entries)


# ------------------------------------------------------------ retrieval
def retrieve(query: str, k: int = 3, store: str | Path | list | tuple = SECTION_STORE) -> list[dict]:
    """Embed ``query`` with the same model, score every chunk by cosine
    similarity and return the top k as dicts (chunk_id, policy_id, text, score),
    sorted by descending score."""
    entries = load_store(store) if isinstance(store, (str, Path)) else store
    q = embed([query])[0]
    scored = [{"chunk_id": e["chunk_id"], "policy_id": e["policy_id"], "text": e["text"],
               "score": cosine_sim(q, e["vector"]), **({"policies": e["policies"]} if "policies" in e else {})}
              for e in entries]
    scored.sort(key=lambda r: r["score"], reverse=True)
    return scored[:k]


def keyword_tokens(s: str) -> set[str]:
    """Lowercased words with stop words removed (no stemming), for the keyword baseline."""
    return {t for t in clean_text(s) if t not in STOP_WORDS}


def keyword_retrieve(query: str, k: int = 3, store: str | Path | list | tuple = SECTION_STORE) -> list[dict]:
    """Baseline: score = number of distinct query words the chunk contains.
    Ties keep handbook order (stable sort)."""
    entries = load_store(store) if isinstance(store, (str, Path)) else store
    qw = keyword_tokens(query)
    scored = [{"chunk_id": e["chunk_id"], "policy_id": e["policy_id"], "text": e["text"],
               "score": len(qw & keyword_tokens(e["text"])), **({"policies": e["policies"]} if "policies" in e else {})}
              for e in entries]
    scored.sort(key=lambda r: r["score"], reverse=True)
    return scored[:k]


def is_correct(result: dict, policy: str) -> bool:
    """Section chunk: same policy ID. Fixed chunk: overlaps the policy's section."""
    return policy in result.get("policies", [result["policy_id"]])


# ------------------------------------------------------------ evaluation
EVAL_QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]
OUT_OF_SCOPE = ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees",
                "How do I invest in mutual funds?"]


def evaluate_retrieval() -> dict:
    """hit@1 / hit@3 for semantic (sections, fixed) and keyword (sections, fixed)."""
    methods = {"semantic + section chunks": (retrieve, SECTION_STORE),
               "semantic + fixed 200-char chunks": (retrieve, FIXED_STORE),
               "keyword + section chunks": (keyword_retrieve, SECTION_STORE),
               "keyword + fixed 200-char chunks": (keyword_retrieve, FIXED_STORE)}
    per_q, summary = [], {}
    for name, (fn, store) in methods.items():
        h1 = h3 = 0
        for i, (q, pol) in enumerate(EVAL_QUESTIONS):
            res = fn(q, k=3, store=store)
            hit1, hit3 = is_correct(res[0], pol), any(is_correct(r, pol) for r in res)
            h1, h3 = h1 + hit1, h3 + hit3
            if len(per_q) <= i:
                per_q.append({"#": i + 1, "question": q, "correct": pol})
            label = res[0]["chunk_id"] if res[0]["chunk_id"].startswith("P") else f"{res[0]['chunk_id']} ({'/'.join(res[0]['policies'])})"
            per_q[i][name] = f"{label} {'✓' if hit1 else '✗'} ({res[0]['score']:.3f})" if fn is retrieve else \
                f"{label} {'✓' if hit1 else '✗'} ({res[0]['score']} words)"
            per_q[i][name + " hit@3"] = hit3
        summary[name] = {"hit@1": h1, "hit@1 %": 100 * h1 / 12, "hit@3": h3, "hit@3 %": 100 * h3 / 12}
    return {"summary": summary, "per_question": per_q}


if __name__ == "__main__":
    stores = build_stores()
    print({k: len(v) for k, v in stores.items()})
    print(retrieve("refund timeline for UPI"))
