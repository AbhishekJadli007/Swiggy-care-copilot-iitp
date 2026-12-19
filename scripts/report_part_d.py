"""Regenerate the Part D stores and docs/rag_report.md.

Run from the repository root:  python scripts/report_part_d.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.data import ROOT
from src.llm import (MIN_SCORE, NO_POLICY, answer_details, build_prompt, choose_min_score, mock_llm)
from src.rag import (EVAL_QUESTIONS, FIXED_STORE, OUT_OF_SCOPE, SECTION_STORE, build_stores, cosine_sim,
                     evaluate_retrieval, fixed_chunks, load_handbook, retrieve, section_chunks, verify_cosine)
from src.reporting import code_block, md_records, md_table

# Hand-written explanations, keyed by question number; only the ones that apply
# to the actual results are printed (the script checks which case occurred).
KEYWORD_GAP = {
    1: "'food reached after an hour ... the wait' vs handbook 'arrives 30 minutes or more after the promised ETA'",
    2: "'money is back in my bank' vs 'refunds go back to the original payment method'; the shared word 'money' points to P05",
    3: "'forgot to include' vs 'missing or incorrect item': no word in common at all",
    4: "'stone cold and soggy' vs 'cold, stale, spilled'",
    5: "'debited ... did not go through' vs 'deducted ... not confirmed'; 'upi' and 'order' point elsewhere",
    6: "'cash for a 3000 rupee order' vs 'Cash on Delivery ... orders up to 2000 INR': singular 'order' vs plural 'orders', 'rupee' vs 'INR', so P06 only ties",
    7: "'changed my mind' vs 'cancelled'",
    8: "'two coupons together' vs 'one promo code ... not combinable'",
    9: "'new SIM' vs 'mobile number'",
    10: "'freezes' vs 'freezing'",
    11: "'delivery fee on small orders' vs 'free delivery on orders above 199 INR'",
    12: "'nobody solved my issue for three days' vs 'unresolved for 48 hours ... escalated'",
}
SEMANTIC_FAIL = {
    1: "the question is about late food, but 'food ... after an hour' is close to P04's 'food ... within 1 hour of "
       "delivery', while P01 states delay as '30 minutes or more after the promised ETA' and never says 'hour' or 'wait'",
    12: "the question never says 'escalate' or 'unresolved'; 'nobody solved my issue' reads like a generic complaint, and "
        "'three days' does not match '48 hours' in a small embedding model, so the generic complaint section wins",
    11: "the fixed chunker splits P11 across two chunks, so neither half carries 'Gold members' and 'free delivery' "
        "together, and the P06/P07 chunk about orders and fees scores higher",
}


def mid_word_examples(chunks: list[dict], text: str, n: int = 3) -> list[dict]:
    """Fixed chunks that start or end inside a word (letters on both sides of the cut)."""
    out = []
    for c in chunks:
        s, e = c["start"], c["end"]
        starts_mid = s > 0 and text[s - 1].isalnum() and text[s].isalnum()
        ends_mid = e < len(text) and text[e - 1].isalnum() and text[e].isalnum()
        if starts_mid or ends_mid:
            first_word = text[s:e].split()[0]
            last_word = text[s:e].split()[-1]
            full_first = re.search(r"\S+$", text[:s]).group(0) + first_word if starts_mid else first_word
            full_last = last_word + re.match(r"\S+", text[e:]).group(0) if ends_mid else last_word
            out.append({**c, "starts_mid": starts_mid, "ends_mid": ends_mid, "first": first_word, "full_first": full_first,
                        "last": last_word, "full_last": full_last})
        if len(out) == n:
            break
    return out


def main() -> None:
    stores = build_stores()
    handbook = load_handbook()
    sec, fix = section_chunks(handbook), fixed_chunks(handbook)
    assert len(sec) == 12 and all(c["policy_id"] == f"P{i:02d}" for i, c in enumerate(sec, 1))

    sec_vecs = np.array([e["vector"] for e in stores["sections"]])
    fix_vecs = np.array([e["vector"] for e in stores["fixed"]])
    assert sec_vecs.shape[1] == 384 and fix_vecs.shape[1] == 384
    allv = np.vstack([sec_vecs, fix_vecs])
    cos = verify_cosine(allv, n_pairs=30)

    examples = mid_word_examples(fix, handbook)
    ev = evaluate_retrieval()
    summ = pd.DataFrame(ev["summary"]).T
    perq = pd.DataFrame(ev["per_question"])

    # questions where keyword fails at top-1 and semantic (sections) succeeds; semantic failures
    kw_fail_sem_ok, sem_fail = [], []
    for i, (q, pol) in enumerate(EVAL_QUESTIONS, 1):
        sem = retrieve(q, 3, SECTION_STORE)
        from src.rag import keyword_retrieve, is_correct
        kw = keyword_retrieve(q, 3, SECTION_STORE)
        if not is_correct(kw[0], pol) and is_correct(sem[0], pol):
            kw_fail_sem_ok.append((i, q, kw[0]["chunk_id"], KEYWORD_GAP[i]))
        for name, store in (("section chunks", SECTION_STORE), ("fixed chunks", FIXED_STORE)):
            r = retrieve(q, 3, store)
            if not is_correct(r[0], pol):
                sem_fail.append((i, q, name, r[0]["chunk_id"], any(is_correct(x, pol) for x in r),
                                 SEMANTIC_FAIL.get(i, "paraphrase far from the handbook wording")))

    calib = choose_min_score()
    rows, n_correct, n_refused_out, wrongly_refused = [], 0, 0, []
    for q, pol in EVAL_QUESTIONS + [(q, None) for q in OUT_OF_SCOPE]:
        d = answer_details(q)
        ok = (d["cited"] == pol) if pol else (d["answer"] == NO_POLICY)
        if pol and ok:
            n_correct += 1
        if pol is None and ok:
            n_refused_out += 1
        if pol and d["answer"] == NO_POLICY:
            wrongly_refused.append(q)
        rows.append({"query": q, "expected": pol or "refuse", "top-1 chunk": d["results"][0]["chunk_id"],
                     "top-1 score": d["top_score"], "sufficient (>= MIN_SCORE)": d["sufficient"],
                     "answer": d["answer"], "correct": ok})
    hall = pd.DataFrame(rows)

    demo_q = "Amount debited from my UPI but the order did not go through"
    demo = answer_details(demo_q)
    demo_prompt = demo["prompt"]
    det = all(mock_llm(demo_prompt) == demo["answer"] for _ in range(5))
    refuse_prompt = build_prompt("What is the capital of Australia?", [], None)

    cal_in = pd.DataFrame(calib["in_scope"], columns=["calibration in-scope query", "top-1 score"])
    cal_out = pd.DataFrame(calib["out_of_scope"], columns=["calibration out-of-scope query", "top-1 score"])
    best = calib["best"]

    ex_rows = []
    for c in examples:
        effect = []
        if c["starts_mid"]:
            effect.append(f"starts with the fragment `{c['first']}` (from `{c['full_first']}`)")
        if c["ends_mid"]:
            effect.append(f"ends with the fragment `{c['last']}` (from `{c['full_last']}`)")
        ex_rows.append({"chunk": c["chunk_id"], "overlaps": "/".join(c["policies"]),
                        "text (200 chars)": c["text"].replace("\n", " ⏎ "), "cut": "; ".join(effect)})

    text = f"""# RAG report (Part D)

Generated by `python scripts/report_part_d.py`. Embedding model: all-MiniLM-L6-v2 (384 dimensions), run locally.
The LLM is the deterministic `mock_llm` in `src/llm.py`; no network service or API key is used.

## 1. Chunking

| chunker | chunks | notes |
|---|---|---|
| section chunker (`section_chunks`) | **{len(sec)}** | one per `## Pxx` section; chunk_id = policy ID (P01 ... P12) |
| fixed-size chunker (`fixed_chunks`, 200 characters) | **{len(fix)}** | handbook is {len(handbook):,} characters; the last chunk holds {len(handbook) - 200 * (len(fix) - 1)} |

Three real fixed-size chunks that begin or end in the middle of a word (⏎ marks a line break):

{md_records(ex_rows)}

What this does to meaning: a chunk that starts or stops inside a word or a sentence loses the subject or the number
that the sentence is about. A chunk can contain the end of one policy and the start of the next (most chunks overlap
two sections), so a retrieved chunk may mix two rules, may lack its policy ID heading (and so cannot be cited cleanly),
or may hold the condition of a rule without its outcome, for example a time limit without the amount it applies to.
The embedding of such a chunk is an average of two topics, which also weakens retrieval.

## 2. Embeddings and cosine similarity

* Section matrix: {sec_vecs.shape[0]} x {sec_vecs.shape[1]}; fixed matrix: {fix_vecs.shape[0]} x {fix_vecs.shape[1]} (both asserted to have 384 columns).
* `cosine_sim(a, b) = a·b / (‖a‖ ‖b‖)` is implemented with NumPy dot products. Checked against
  `sklearn.metrics.pairwise.cosine_similarity` on **{cos['pairs']} random vector pairs**:
  largest absolute difference **{cos['max_abs_diff']:.3e}** (tolerance 1e-6).

## 3. Store and retrieval

The section store is `data/processed/policy_store_sections.jsonl` (one JSON object per line: `chunk_id`, `policy_id`,
`title`, `text`, character offsets and the 384-number `vector`); the fixed-chunk store is
`data/processed/policy_store_fixed.jsonl`. No vector-database library is used. `retrieve(query, k=3, store=...)` embeds
the query with the same model, scores every chunk with `cosine_sim` and returns the top k (chunk_id, policy_id, text,
score) sorted by descending score. The keyword baseline `keyword_retrieve` scores a chunk by the number of distinct
query words (lowercased, stop words removed) it contains; ties keep handbook order.

## 4. Retrieval evaluation (12 labelled questions)

A fixed-size chunk counts as correct if it overlaps the correct policy's section.

{md_table(summ, digits=1, index_name="method")}

Top-1 result per question (✓ = correct policy; score in brackets):

{md_table(perq[['#', 'question', 'correct', 'semantic + section chunks', 'semantic + fixed 200-char chunks', 'keyword + section chunks', 'keyword + fixed 200-char chunks']], index=False)}

**Keyword baseline fails but semantic retrieval (section chunks) succeeds**, with the vocabulary gap:

{chr(10).join(f'* Q{i} (keyword top-1 {kw}): {gap}.' for i, q, kw, gap in kw_fail_sem_ok)}

**Semantic retrieval failures** (top-1 wrong):

{chr(10).join(f'* Q{i}, {name}: top-1 {top}, correct policy {"in" if h3 else "not in"} the top 3. Likely reason: {why}.' for i, q, name, top, h3, why in sem_fail)}

## 5. Prompt, mock LLM and the sufficiency threshold

`build_prompt(query, chunks, history)` returns one string with the labelled sections **Goal, Context, Conversation
history, Question, Constraint, Format, Example**. The static part (Goal, Constraint, Format, two worked Examples) lives in
`prompts/system_prompt.md`. Each context line is `[TAG] (kind) text`, where TAG is a policy ID, `MEMORY`, or the policy
ID a tool result is based on (Part E). When no chunk is good enough, the Context section holds the single marker
`INSUFFICIENT_CONTEXT`.

`mock_llm(prompt)` parses only the Context and Question sections of the prompt it is given. If the context is marked
insufficient it returns exactly `{NO_POLICY}`. Otherwise it uses only the **first** context chunk: for a policy chunk it
keeps the two sentences sharing the most stemmed words with the question (in handbook order), for a tool or memory
chunk it uses the chunk text; it caps the answer under 80 words and ends it with the chunk's tag, e.g. `[P05]`.
It is deterministic: 5 repeated calls on the same prompt gave the same output = **{det}**, and it imports nothing that
can reach a network.

Full prompt for "{demo_q}":

{code_block(demo_prompt, 'text')}

`mock_llm` output: `{demo['answer']}`

Prompt for an out-of-scope question (Context section only): `{refuse_prompt.split('### Context')[1].split('###')[0].strip()}` → `{mock_llm(refuse_prompt)}`

### Choosing MIN_SCORE from evidence

MIN_SCORE was chosen on a **separate calibration set** of 12 in-scope paraphrases and 12 off-topic questions (listed in
`src/llm.py`, none of them among the 15 evaluation queries), so the evaluation below is not used to tune it.
`choose_min_score()` tries the midpoint between every pair of adjacent sorted scores and keeps the one with the fewest
calibration errors (widest gap on ties): best = **{best['threshold']:.4f}**, between {best['between'][0]:.4f} and
{best['between'][1]:.4f}, with {best['errors']} calibration error(s). Rounded: **MIN_SCORE = {MIN_SCORE}**.

{md_table(cal_in.sort_values('top-1 score'), index=False)}

{md_table(cal_out.sort_values('top-1 score', ascending=False), index=False)}

The one calibration error is "What is the price of gold today?", which scores {max(s for _, s in calib['out_of_scope']):.3f}
against P11 (Gold membership): the word "gold" fools the embedding. A similarity threshold alone cannot catch such
lexical traps; a production system would add an intent check.

## 6. Hallucination check (12 in-scope + 3 out-of-scope, MIN_SCORE = {MIN_SCORE})

{md_table(hall, digits=3, index=False)}

* In-scope questions answered with the correct policy ID: **{n_correct} of 12**.
* Out-of-scope questions refused with exactly `{NO_POLICY}`: **{n_refused_out} of 3**.
* In-scope questions wrongly refused by MIN_SCORE: **{len(wrongly_refused)}**{(' (' + '; '.join(wrongly_refused) + ')') if wrongly_refused else ''}.
  The lowest in-scope top-1 score is {hall.loc[hall['expected'] != 'refuse', 'top-1 score'].min():.3f} and the highest out-of-scope score is
  {hall.loc[hall['expected'] == 'refuse', 'top-1 score'].max():.3f}, so MIN_SCORE separates them, but with a small margin on the low side.
* The wrong citations come from retrieval, not from the LLM: when the top-1 chunk is the wrong policy, the mock answers
  faithfully from that wrong policy. The answer is still grounded (it never invents a rule), but it is off-topic.

## 7. RAG versus fine-tuning

The care handbook is short, authoritative and changes often: the 30- and 60-minute delay limits, the INR 50/100
credits or the 2,000 INR cash cap can be edited at any time. With retrieval, an edit to `policies.md` followed by
`python -m src.rag` (seconds, no training) changes every future answer, and each answer quotes the exact text and
policy ID, so a reviewer can check it. A fine-tuned model would bake the old numbers into its weights, would need new
training data and a retraining run for every policy change, could still mix old and new rules, and cannot point to
the clause it used. Retrieval also lets the system refuse when nothing relevant is found, which a fine-tuned model
does not do reliably.
A trained model is the better tool for **refund-risk prediction (Part B)**: the answer is a probability learned from
thousands of labelled historical orders (delay, rating, items, payment mode), a statistical pattern that no document
contains and that retrieval cannot compute. The same holds for **ticket routing (Part C)**, which learns from 720
labelled examples.
"""
    (ROOT / "docs" / "rag_report.md").write_text(text, encoding="utf-8")
    print("wrote docs/rag_report.md:", n_correct, "/12 correct,", n_refused_out, "/3 refused, wrongly refused", len(wrongly_refused))


if __name__ == "__main__":
    main()
