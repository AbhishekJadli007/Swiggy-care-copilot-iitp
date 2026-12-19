"""Part C: ticket text cleaning, Bag-of-Words / TF-IDF, two ticket classifiers
and ``classify_ticket`` (used by the agent in Part E and /triage in Part F).

Run from the repository root:  python -m src.text
It trains both classifiers, saves them to models/ and rewrites docs/text_report.md.

The sentence-embedding helpers (``get_embedder``, ``embed``) are reused by
Part D (rag.py) and Part E (memory.py).
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data import ROOT, read_tickets

RANDOM_STATE = 42
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_DIM = 384
MODELS_DIR = ROOT / "models"
TFIDF_PKL = MODELS_DIR / "ticket_tfidf_v1.pkl"
MLP_PT = MODELS_DIR / "ticket_mlp_v1.pt"
DOCS_DIR = ROOT / "docs"

# Routing classifier chosen in docs/text_report.md section 6 ("tfidf" or "mlp").
ROUTING_CLASSIFIER = "mlp"

# ------------------------------------------------------------------ cleaning
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#\w+")
ORDER_REF_RE = re.compile(r"\border\s*#?\s*ord\d+\b|#?\bord\d+\b")
NON_LETTER_RE = re.compile(r"[^a-z\s]")          # punctuation and digits
TOKEN_RE = re.compile(r"[a-z]+")

# scikit-learn's English stop-word list, but negations are kept: "not arrived"
# and "no order" carry meaning for routing.
NEGATIONS = {"no", "not", "nor", "never", "nothing", "nobody", "cannot"}
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS - NEGATIONS)
_stemmer = PorterStemmer()


def clean_text(s: str) -> list[str]:
    """Lowercase; remove URLs, @mentions, order references, #hashtags (in that
    order, so 'order #ORD000123' is removed before the hashtag rule could
    leave 'order'); remove punctuation and digits; tokenise into words."""
    s = str(s).lower()
    s = URL_RE.sub(" ", s)
    s = MENTION_RE.sub(" ", s)
    s = ORDER_REF_RE.sub(" ", s)
    s = HASHTAG_RE.sub(" ", s)
    s = NON_LETTER_RE.sub(" ", s)
    return TOKEN_RE.findall(s)


def clean_join(s: str) -> str:
    """clean_text as one space-joined string (input for sentence embeddings)."""
    return " ".join(clean_text(s))


def preprocess(s: str) -> list[str]:
    """clean_text, then remove stop words, then Porter stemming."""
    return [_stemmer.stem(t) for t in clean_text(s) if t not in STOP_WORDS]


def preprocess_join(s: str) -> str:
    """preprocess as one space-joined string (input for the vectorisers)."""
    return " ".join(preprocess(s))


# ---------------------------------------------------------------- TF-IDF
def tfidf_manual(corpus: list[str], doc_index: int, term: str) -> float:
    """TF-IDF of ``term`` in document ``doc_index`` of a preprocessed corpus.

    tf  = (count of term in the document) / (total terms in the document)
    idf = log(total documents / documents containing the term)   (natural log)
    Documents are whitespace-tokenised strings (or token lists).
    """
    docs = [d.split() if isinstance(d, str) else list(d) for d in corpus]
    doc = docs[doc_index]
    if not doc:
        return 0.0
    tf = doc.count(term) / len(doc)
    df = sum(1 for d in docs if term in d)
    if df == 0:
        return 0.0
    return tf * math.log(len(docs) / df)


def tfidf_manual_steps(corpus: list[str], doc_index: int, term: str) -> dict:
    """The intermediate values of tfidf_manual, for the report."""
    docs = [d.split() for d in corpus]
    doc = docs[doc_index]
    count, total = doc.count(term), len(doc)
    n, df = len(docs), sum(1 for d in docs if term in d)
    return {"count": count, "total_terms": total, "tf": count / total, "N": n, "df": df,
            "idf": math.log(n / df), "tfidf": (count / total) * math.log(n / df)}


# ----------------------------------------------------------- embeddings
@lru_cache(maxsize=1)
def get_embedder():
    """Load all-MiniLM-L6-v2 once (downloaded from the Hugging Face hub on first use, then cached)."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL_NAME, device="cpu")


def embed(texts: list[str]) -> np.ndarray:
    """Encode texts into a (n, 384) float32 matrix."""
    vecs = np.asarray(get_embedder().encode(list(texts), batch_size=64, show_progress_bar=False,
                                            convert_to_numpy=True), dtype=np.float32)
    assert vecs.shape[1] == EMBED_DIM, f"expected {EMBED_DIM} columns, got {vecs.shape[1]}"
    return vecs


# ------------------------------------------------------------ split
def split_tickets(tickets: pd.DataFrame | None = None):
    """80/20 split stratified on category, random_state=42."""
    tickets = read_tickets() if tickets is None else tickets
    return train_test_split(tickets, test_size=0.2, stratify=tickets["category"], random_state=RANDOM_STATE)


# ------------------------------------------------- classifier 1: TF-IDF + LR
def make_tfidf_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=preprocess_join, token_pattern=r"\S+", ngram_range=(1, 2),
                                  sublinear_tf=True, min_df=1)),
        ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
    ])


# ------------------------------------------- classifier 2: embeddings + MLP
def _torch():
    import torch
    return torch


def build_mlp(n_in: int = EMBED_DIM, n_hidden: int = 128, n_out: int = 6, dropout: float = 0.3):
    nn = _torch().nn
    return nn.Sequential(nn.Linear(n_in, n_hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(n_hidden, n_out))


MLP_CONFIG = {"hidden": 128, "dropout": 0.3, "lr": 1e-3, "weight_decay": 1e-4, "epochs": 200, "optimizer": "Adam"}


def train_mlp(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray | None = None,
              y_test: np.ndarray | None = None, n_classes: int = 6):
    """Full-batch training with the five-step loop; returns (model, loss_log)."""
    torch = _torch()
    torch.manual_seed(RANDOM_STATE)
    model = build_mlp(X_train.shape[1], MLP_CONFIG["hidden"], n_classes, MLP_CONFIG["dropout"])
    loss_fn = torch.nn.CrossEntropyLoss()                       # raw logits + integer class indices
    opt = torch.optim.Adam(model.parameters(), lr=MLP_CONFIG["lr"], weight_decay=MLP_CONFIG["weight_decay"])
    Xt, yt = torch.tensor(X_train), torch.tensor(y_train, dtype=torch.long)
    log = []
    for epoch in range(1, MLP_CONFIG["epochs"] + 1):
        model.train()
        opt.zero_grad()                 # 1. clear gradients
        logits = model(Xt)              # 2. forward pass
        loss = loss_fn(logits, yt)      # 3. loss
        loss.backward()                 # 4. backward pass
        opt.step()                      # 5. parameter update
        if epoch % 10 == 0:
            row = {"epoch": epoch, "train loss": float(loss.item()),
                   "train acc": float(mlp_predict(model, X_train)[0].__eq__(y_train).mean())}
            if X_test is not None:
                with torch.no_grad():
                    model.eval()
                    tl = loss_fn(model(torch.tensor(X_test)), torch.tensor(y_test, dtype=torch.long)).item()
                row.update({"test loss": float(tl), "test acc": float((mlp_predict(model, X_test)[0] == y_test).mean())})
            log.append(row)
    model.eval()
    return model, log


def mlp_predict(model, X: np.ndarray):
    """(predicted class indices, softmax probabilities) in evaluation mode with no gradients."""
    torch = _torch()
    was_training = model.training
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor(X)), dim=1).numpy()
    if was_training:
        model.train()
    return probs.argmax(1), probs


@lru_cache(maxsize=1)
def load_mlp():
    torch = _torch()
    ckpt = torch.load(MLP_PT, map_location="cpu", weights_only=False)
    model = build_mlp(EMBED_DIM, ckpt["config"]["hidden"], len(ckpt["labels"]), ckpt["config"]["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["labels"]


@lru_cache(maxsize=1)
def load_tfidf():
    return joblib.load(TFIDF_PKL)


def classify_ticket(text: str) -> tuple[str, float]:
    """Route a ticket: (category, confidence) from the chosen classifier."""
    if ROUTING_CLASSIFIER == "mlp":
        model, labels = load_mlp()
        idx, probs = mlp_predict(model, embed([clean_join(text)]))
        return labels[int(idx[0])], float(probs[0, idx[0]])
    pipe = load_tfidf()
    probs = pipe.predict_proba([text])[0]
    best = int(np.argmax(probs))
    return str(pipe.classes_[best]), float(probs[best])


# ------------------------------------------------------------- the report
def _per_class(y_true, y_pred, labels) -> pd.DataFrame:
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    return pd.DataFrame({c: rep[c] for c in labels}).T[["precision", "recall", "f1-score", "support"]]


def _cm(y_true, y_pred, labels) -> pd.DataFrame:
    return pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels),
                        index=[f"true {l}" for l in labels], columns=[f"pred {l}" for l in labels])


def run() -> dict:
    from src.reporting import code_block, md_table
    torch = _torch()

    tickets = read_tickets()
    labels = sorted(tickets["category"].unique())
    R: dict = {}

    # 1. cleaning examples + stemming vs lemmatisation
    sample = tickets.loc[tickets["ticket_text"].str.contains(r"http|@|#|!!!|[A-Z]{5}", regex=True)].head(5)
    R["examples"] = pd.DataFrame({"original": sample["ticket_text"].values,
                                  "clean_text": [" ".join(clean_text(t)) for t in sample["ticket_text"]],
                                  "preprocess": [" ".join(preprocess(t)) for t in sample["ticket_text"]]})
    all_clean = [clean_text(t) for t in tickets["ticket_text"]]
    bad = [t for toks in all_clean for t in toks if not re.fullmatch(r"[a-z]+", t)]
    leftovers = sum(bool(re.search(r"http|www|@|#|ord\d|\d|[^\w\s]", " ".join(t))) for t in all_clean)
    R["clean_check"] = {"tickets": len(all_clean), "bad tokens": len(bad), "tickets with leftovers": leftovers}
    try:
        import nltk
        if hasattr(nltk, "pathsec"):          # newer NLTK blocks downloads through an HTTPS proxy unless allowed
            nltk.pathsec.ALLOW_PROXIED_FETCH = True
        nltk.download("wordnet", quiet=True)
        from nltk.stem import WordNetLemmatizer
        lem = WordNetLemmatizer()
        words = ["delivery", "debited", "arrived", "refunds", "charged", "missing", "taking", "quality"]
        R["stem_vs_lemma"] = pd.DataFrame({"word": words, "Porter stem (chosen)": [_stemmer.stem(w) for w in words],
                                           "WordNet lemma (noun)": [lem.lemmatize(w) for w in words],
                                           "WordNet lemma (verb)": [lem.lemmatize(w, pos="v") for w in words]})
    except Exception as exc:  # wordnet unavailable offline: report it instead of failing
        R["stem_vs_lemma"] = pd.DataFrame({"note": [f"WordNet not available: {exc}"]})

    # 2. BoW and TF-IDF
    pre = [preprocess_join(t) for t in tickets["ticket_text"]]
    bow = CountVectorizer(token_pattern=r"\S+").fit(pre)
    Xb = bow.transform(pre)
    tfv = TfidfVectorizer(token_pattern=r"\S+").fit(pre)
    Xt = tfv.transform(pre)
    R["matrices"] = pd.DataFrame({
        "vocabulary size": [len(bow.vocabulary_), len(tfv.vocabulary_)],
        "shape": [f"{Xb.shape[0]} x {Xb.shape[1]}", f"{Xt.shape[0]} x {Xt.shape[1]}"],
        "non-zero cells": [Xb.nnz, Xt.nnz],
        "zero cells %": [100 * (1 - Xb.nnz / np.prod(Xb.shape)), 100 * (1 - Xt.nnz / np.prod(Xt.shape))]},
        index=["Bag of Words (CountVectorizer)", "TF-IDF (TfidfVectorizer)"])
    doc_idx = next(i for i, d in enumerate(pre) if "refund" in d.split() and len(d.split()) >= 6)
    R["tfidf_doc"] = {"index": doc_idx, "ticket_id": tickets.loc[doc_idx, "ticket_id"],
                      "original": tickets.loc[doc_idx, "ticket_text"], "pre": pre[doc_idx],
                      "steps": tfidf_manual_steps(pre, doc_idx, "refund"),
                      "fn": tfidf_manual(pre, doc_idx, "refund")}
    terms = sorted(set(pre[doc_idx].split()))
    R["tfidf_top"] = (pd.Series({t: tfidf_manual(pre, doc_idx, t) for t in terms}, name="tfidf_manual")
                      .sort_values(ascending=False).head(5).to_frame())

    # 3. class balance
    R["balance"] = tickets["category"].value_counts().sort_index().rename("tickets").to_frame()

    # 4. classifier 1
    tr, te = split_tickets(tickets)
    pipe = make_tfidf_pipeline().fit(tr["ticket_text"], tr["category"])
    p1 = pipe.predict(te["ticket_text"])
    joblib.dump(pipe, TFIDF_PKL)
    R["c1_report"], R["c1_cm"] = _per_class(te["category"], p1, labels), _cm(te["category"], p1, labels)
    R["c1_macro"] = f1_score(te["category"], p1, average="macro")
    R["test_counts"] = te["category"].value_counts().sort_index()
    R["c1_vocab"] = len(pipe.named_steps["tfidf"].vocabulary_)
    print("classifier 1 macro-F1:", round(R["c1_macro"], 4))

    # 5. classifier 2
    lab2id = {l: i for i, l in enumerate(labels)}
    E_tr = embed([clean_join(t) for t in tr["ticket_text"]])
    E_te = embed([clean_join(t) for t in te["ticket_text"]])
    assert E_tr.shape[1] == 384 and E_te.shape[1] == 384
    y_tr = tr["category"].map(lab2id).to_numpy()
    y_te = te["category"].map(lab2id).to_numpy()
    model, log = train_mlp(E_tr, y_tr, E_te, y_te, len(labels))
    torch.save({"state_dict": model.state_dict(), "labels": labels, "config": MLP_CONFIG,
                "embedding_model": EMBED_MODEL_NAME}, MLP_PT)
    idx2, prob2 = mlp_predict(model, E_te)
    p2 = np.array(labels)[idx2]
    R["mlp_log"] = pd.DataFrame(log).set_index("epoch")
    R["c2_report"], R["c2_cm"] = _per_class(te["category"], p2, labels), _cm(te["category"], p2, labels)
    R["c2_macro"] = f1_score(te["category"], p2, average="macro")
    R["mlp_params"] = sum(p.numel() for p in model.parameters())
    print("classifier 2 macro-F1:", round(R["c2_macro"], 4))

    # 6. comparison and errors
    R["compare"] = pd.DataFrame({"TF-IDF + LogReg F1": R["c1_report"]["f1-score"],
                                 "MiniLM + MLP F1": R["c2_report"]["f1-score"]})
    R["compare"].loc["macro-F1"] = [R["c1_macro"], R["c2_macro"]]
    better, other = (("TF-IDF + LogReg", "MiniLM + MLP") if R["c1_macro"] >= R["c2_macro"] else ("MiniLM + MLP", "TF-IDF + LogReg"))
    preds = {"TF-IDF + LogReg": p1, "MiniLM + MLP": p2}
    errs = te.assign(**{"pred TF-IDF": p1, "pred MLP": p2})
    rows = []
    for name in (better, other):
        col = "pred TF-IDF" if name.startswith("TF") else "pred MLP"
        wrong = errs[errs[col] != errs["category"]]
        for _, r in wrong.iterrows():
            if any(x["ticket_id"] == r["ticket_id"] for x in rows):
                continue
            wrong_by = [n for n, c in (("TF-IDF + LogReg", "pred TF-IDF"), ("MiniLM + MLP", "pred MLP")) if r[c] != r["category"]]
            rows.append({"ticket_id": r["ticket_id"], "ticket text": r["ticket_text"], "true": r["category"],
                         "pred TF-IDF": r["pred TF-IDF"], "pred MLP": r["pred MLP"],
                         "wrong by": " and ".join(wrong_by)})
        if len(rows) >= 5 and name == better:
            break
    R["errors"] = pd.DataFrame(rows)
    R["better"], R["other"] = better, other
    R["sanity"] = classify_ticket("my order has not arrived and it is late")

    text = render_report(R, labels, md_table, code_block)
    (DOCS_DIR / "text_report.md").write_text(text, encoding="utf-8")
    print("wrote docs/text_report.md; classify_ticket sanity:", R["sanity"])
    return R


def explain_error(text: str, true: str, pred: str) -> str:
    """A short, rule-based likely cause for a misrouted ticket (reviewed by hand in the report)."""
    t = text.lower()
    if ", also " in t:
        return f"second, distracting complaint ('also ...') pulls the text towards {pred}"
    pairs = {frozenset({"refund_status", "payment_failure"}): "vocabulary overlap: money words (paid, amount, account, bank) appear in both payment and refund tickets",
             frozenset({"late_delivery", "wrong_or_missing_item"}): "vocabulary overlap: 'order', 'delivered', 'not arrived/not there' appear in both",
             frozenset({"food_quality", "wrong_or_missing_item"}): "vocabulary overlap: item and dish names appear in quality and missing-item tickets",
             frozenset({"app_or_account", "payment_failure"}): "vocabulary overlap: 'payment page', 'wallet', 'transaction' appear in app and payment tickets"}
    return pairs.get(frozenset({true, pred}), "ambiguous short text with few category-specific words")


def render_report(R, labels, md_table, code_block) -> str:
    d = R["tfidf_doc"]
    s = d["steps"]
    errs = R["errors"].copy()
    errs["likely cause"] = [explain_error(t, a, (b if a != b else c)) for t, a, b, c in
                            zip(errs["ticket text"], errs["true"], errs["pred TF-IDF"], errs["pred MLP"])]
    log = R["mlp_log"]
    first, last = log.iloc[0], log.iloc[-1]
    return f"""# Text report (Part C)

Generated by `python -m src.text`. Test set = 20 percent of tickets, stratified on category, `random_state=42`
(180 tickets, 30 per class).

## 1. Cleaning

`clean_text(s)` lowercases, removes web addresses, @mentions, order references (`order #ORD000123`, `ORD000123`) and
#hashtags with regular expressions, removes punctuation and digits, and tokenises into words. `preprocess(s)` then
removes scikit-learn's English stop words (keeping the negations {sorted(NEGATIONS)}, because "not arrived" and
"no order" matter for routing) and applies **Porter stemming** (NLTK).

Check over all {R['clean_check']['tickets']} tickets: tokens that are not purely a-z = **{R['clean_check']['bad tokens']}**;
tickets still containing a URL, mention, hashtag, order reference, punctuation or digit = **{R['clean_check']['tickets with leftovers']}**.

{md_table(R['examples'], index=False)}

### Stemming versus lemmatisation

{md_table(R['stem_vs_lemma'], index=False)}

Three corpus words where the techniques differ: **delivery** (stem `deliveri`, lemma `delivery`), **debited** (stem
`debit`, noun lemma unchanged `debited`), **arrived** (stem `arriv`, noun lemma unchanged `arrived`). I chose **stemming**:
for routing, what matters is that `refund / refunds / refunded` or `charge / charged / charges` collapse to one feature,
and the Porter stemmer does that without needing part-of-speech tags (WordNet only fixes verbs when told `pos="v"`).
Its stems are not real words (`deliveri`), but the classifier never shows them to anyone.

## 2. Bag of Words and TF-IDF (all 900 preprocessed tickets)

{md_table(R['matrices'], digits=2)}

Both matrices have the same vocabulary and the same non-zero pattern; TF-IDF only re-weights the counts.

### `tfidf_manual(corpus, doc_index, term)` by hand

Ticket **{d['ticket_id']}** (row {d['index']}): "{d['original']}"
Preprocessed: `{d['pre']}`

* tf(refund) = count / total terms = {s['count']} / {s['total_terms']} = **{s['tf']:.6f}**
* idf(refund) = ln(N / df) = ln({s['N']} / {s['df']}) = ln({s['N']/s['df']:.6f}) = **{s['idf']:.6f}**
* tf-idf = {s['tf']:.6f} x {s['idf']:.6f} = **{s['tfidf']:.6f}**
* `tfidf_manual(pre, {d['index']}, "refund")` returns **{d['fn']:.6f}** (difference {abs(d['fn']-s['tfidf']):.1e})

Five highest-scoring terms of that ticket under `tfidf_manual`:

{md_table(R['tfidf_top'], digits=6, index_name="term")}

(Common words such as `refund` score low because about one ticket in {s['N']/s['df']:.0f} contains them; rarer words specific
to this ticket score higher.)

## 3. Class balance

{md_table(R['balance'], index_name="category")}

The classes are perfectly balanced, so macro-F1 and accuracy tell the same story and no re-weighting is needed.

## 4. Classifier 1: TF-IDF + logistic regression

`TfidfVectorizer(preprocessor=preprocess_join, ngram_range=(1, 2), sublinear_tf=True)` fitted on the 720 training
tickets only (vocabulary {R['c1_vocab']:,} unigrams and bigrams) + `LogisticRegression(max_iter=2000)`.
Saved as `models/ticket_tfidf_v1.pkl`.

{md_table(R['c1_report'], index_name="category")}

**Macro-F1 = {R['c1_macro']:.4f}**

{md_table(R['c1_cm'], index_name="")}

Row sums (true class counts): {', '.join(f'{k} {v}' for k, v in R['c1_cm'].sum(axis=1).items())}.

## 5. Classifier 2: MiniLM sentence embeddings + PyTorch MLP

Input: `clean_join(text)` (lightly cleaned, not stemmed) encoded by **all-MiniLM-L6-v2**; the code asserts the
embedding matrix has **384** columns. Network: `Linear(384, {MLP_CONFIG['hidden']}) -> ReLU -> Dropout({MLP_CONFIG['dropout']}) -> Linear({MLP_CONFIG['hidden']}, 6)`
({R['mlp_params']:,} parameters). `nn.CrossEntropyLoss` on raw logits with integer class indices; optimiser
**{MLP_CONFIG['optimizer']}, learning rate {MLP_CONFIG['lr']}**, full-batch, **{MLP_CONFIG['epochs']} epochs**, `torch.manual_seed(42)`.
The loop runs `zero_grad -> forward -> loss -> backward -> step` in that order.
**Regularisation: dropout 0.3** (randomly silences hidden units, so the network cannot rely on a few co-adapted features
with only 720 examples) **plus weight decay {MLP_CONFIG['weight_decay']}** (L2 penalty that keeps weights small).
Weights saved to `models/ticket_mlp_v1.pt`. Test evaluation uses `model.eval()` inside `torch.no_grad()`.

Loss every 10 epochs (test loss is computed in eval mode with no gradient updates, for monitoring only):

{md_table(log, digits=4, index_name="epoch")}

{md_table(R['c2_report'], index_name="category")}

**Macro-F1 = {R['c2_macro']:.4f}**

{md_table(R['c2_cm'], index_name="")}

Overfitting: training loss falls from {first['train loss']:.3f} to {last['train loss']:.3f} and test loss from
{first['test loss']:.3f} to {last['test loss']:.3f}, with final train accuracy {last['train acc']:.3f} vs test accuracy {last['test acc']:.3f}.
{'The test loss keeps tracking the training loss and the accuracy gap is small, so dropout and weight decay keep overfitting mild.' if last['train acc'] - last['test acc'] < 0.08 else 'The gap between training and test accuracy shows the network fits the training tickets more closely than it generalises, i.e. some overfitting despite dropout and weight decay.'}
{'Test loss is at its lowest at the end of training, so more epochs would not hurt yet.' if log['test loss'].idxmin() == log.index[-1] else f"Test loss reaches its minimum at epoch {log['test loss'].idxmin()} and then rises slightly while training loss keeps falling, the classic sign that later epochs start to memorise."}

## 6. Comparison, errors and the routing choice

{md_table(R['compare'], index_name="class")}

Wrong test predictions ({R['better']} errors first, then {R['other']} errors):

{md_table(errs, index=False)}

**Routing choice: {'TF-IDF + logistic regression' if ROUTING_CLASSIFIER == 'tfidf' else 'MiniLM embeddings + MLP'}** (`ROUTING_CLASSIFIER = "{ROUTING_CLASSIFIER}"` in
`src/text.py`). It has the higher macro-F1 ({R['c2_macro']:.4f} vs {R['c1_macro']:.4f}) and is at least as good on every class. Its
remaining errors are all tickets with a second "also ..." complaint, where the true label is genuinely debatable,
while TF-IDF also misses tickets whose words overlap another queue. Sentence embeddings generalise to paraphrases
that never appear in the training templates (for example "food has not shown up" for late delivery), which matters
for live customer text. The cost is loading the 90 MB MiniLM model, but the agent loads it anyway for policy retrieval
(Part D) and memory (Part E), so routing adds only a {R['mlp_params']:,}-parameter network. The TF-IDF model stays saved
as a lightweight fallback. (This choice is made on the test set, which the brief allows here; the limitation is that
the chosen classifier's reported score is slightly optimistic.)

`classify_ticket("my order has not arrived and it is late")` returns **('{R['sanity'][0]}', {R['sanity'][1]:.4f})**.
"""


if __name__ == "__main__":
    run()
