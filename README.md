# Swiggy Care Copilot

## Overview

The Swiggy Care Copilot is one Python repository that helps a food-delivery care team act before customers complain.
It is built in six connected Parts, and every later Part imports the code, data and models of the earlier ones:

| Part | What it does | Main code | Report |
|---|---|---|---|
| A | Audits, cleans and feature-engineers 4,080 synthetic orders | `src/data.py`, `src/features.py` | `docs/data_audit.md`, `docs/eda_findings.md` |
| B | Segments customers (K-Means) and predicts refund risk (tuned XGBoost, cost-based threshold) | `src/segments.py`, `src/train.py`, `src/predict.py` | `docs/modelling_report.md`, `models/model_registry.md` |
| C | Cleans ticket text and routes tickets to six queues (TF-IDF + logistic regression; MiniLM + PyTorch MLP) | `src/text.py` | `docs/text_report.md` |
| D | Answers policy questions from `policies.md` with retrieval and a deterministic mock LLM that cites the policy ID | `src/rag.py`, `src/llm.py`, `prompts/system_prompt.md` | `docs/rag_report.md` |
| E | A tool-using care agent with conversation memory (buffer, key facts, vector recall) | `src/tools.py`, `src/memory.py`, `src/agent.py` | `docs/agent_report.md` |
| F | A local FastAPI service, batch vs real-time scoring, model card and monitoring plan | `app.py`, `src/predict.py` | `docs/api_log.md`, this README |

All data is **synthetic**, produced by `src/generate_data.py` (fixed seed 2604). It imitates the structure of a
food-delivery care operation; it is not Swiggy's data and contains no real customer information. Everything runs
on a laptop CPU, for free, with no API key: the "LLM" is the deterministic `mock_llm` in `src/llm.py`. Money is in INR
throughout.

## Setup

Python 3.13 (tested on Linux, CPU only).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

* The sentence-embedding model `all-MiniLM-L6-v2` is downloaded once from the public Hugging Face model hub on first
  use (no account or key), then cached and run locally. After that you can set `HF_HUB_OFFLINE=1`.
* `scripts/` and `src/text.py` download the NLTK WordNet data (free) only to print the stemming-versus-lemmatisation
  comparison in the text report; the pipeline itself uses the Porter stemmer, which needs no download.
* macOS: run `brew install libomp` before using XGBoost.

## How to reproduce

Run from the repository root, in this order (or simply `./run_all.sh`, which runs exactly these commands):

```bash
python src/generate_data.py            # 1. data/raw/orders.csv, tickets.csv, policies.md (never edited afterwards)
python scripts/report_part_a.py        # 2. Part A: data/processed/orders_clean.csv, orders_features.csv,
                                       #    cleaning_params.json, docs/data_audit.md, docs/eda_findings.md
python -m src.train                    # 3. Part B: customer_segments.csv, orders_model.csv, models/segmenter.pkl,
                                       #    model_v1.pkl, model_v2.pkl, model_registry.md, docs/modelling_report.md (~4 min)
python -m src.text                     # 4. Part C: models/ticket_tfidf_v1.pkl, ticket_mlp_v1.pt, docs/text_report.md
python scripts/report_part_d.py        # 5. Part D: data/processed/policy_store_*.jsonl, docs/rag_report.md
python scripts/report_part_e.py        # 6. Part E: docs/agent_report.md
python scripts/report_part_f.py        # 7. Part F: starts the API on 127.0.0.1:8000, docs/api_log.md, risk_scores.csv
python -m pytest -q                    # 8. acceptance checks (18 tests)
```

To use the API yourself:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
# then, for example:
curl -s -X POST 127.0.0.1:8000/triage -H 'Content-Type: application/json' -d '{"text": "my food is very late"}'
curl -s -X POST 127.0.0.1:8000/ask    -H 'Content-Type: application/json' -d '{"message": "How long does a card refund take?", "session_id": "s1"}'
```

Every report in `docs/` is written by the script named at its top, so every number in it comes from a code run.

## Repository layout

```
.
├── README.md, requirements.txt, run_all.sh
├── app.py                         # Part F: FastAPI app (/health, /predict-risk, /triage, /ask)
├── data/
│   ├── raw/                       # orders.csv, tickets.csv, policies.md, exactly as the generator writes them
│   └── processed/                 # every derived file (clean orders, features, segments, stores, risk scores)
├── notebooks/                     # optional exploration (not used by the pipeline)
├── src/
│   ├── generate_data.py           # the brief's generator, unchanged
│   ├── data.py, features.py       # Part A
│   ├── segments.py, train.py      # Part B
│   ├── predict.py                 # Parts B and F: load_model, predict_one, predict_batch, RISK_THRESHOLD
│   ├── text.py                    # Part C: clean_text, preprocess, tfidf_manual, classifiers, classify_ticket, embed
│   ├── rag.py, llm.py             # Part D: chunkers, cosine_sim, retrieve; build_prompt, mock_llm, answer
│   ├── tools.py, memory.py, agent.py   # Part E
│   └── reporting.py               # Markdown table helpers for the reports
├── scripts/                       # report_part_a/d/e/f.py: regenerate the reports for Parts A, D, E, F
├── models/                        # segmenter.pkl, model_v1.pkl, model_v2.pkl, ticket_tfidf_v1.pkl,
│                                  # ticket_mlp_v1.pt, feature_columns.json, train_results.json, model_registry.md
├── prompts/system_prompt.md       # static part of the prompt (Goal, Constraint, Format, Example)
├── docs/                          # the seven Markdown reports
└── tests/test_acceptance.py       # acceptance checks from the brief
```

## Versions used

| component | version |
|---|---|
| Python | 3.13.18 |
| NumPy | 2.5.5 |
| pandas | 3.1.2 |
| scikit-learn | 1.10.0 |
| XGBoost | 3.4.1 |
| PyTorch (CPU) | 2.16.0 |
| sentence-transformers / transformers | 6.3.0 / 5.27.1 |
| FastAPI / pydantic / uvicorn | 0.168.3 / 2.14.4 / 0.58.0 |

With these versions the generator reproduces the brief's reference counts exactly (4,080 raw rows, 80 duplicates,
4,000 unique orders, 1,048 customers, 169 / 195 missing ratings / ages, 427 refunds = 10.675 percent; 900 tickets;
12 policies), and the agent scenarios see the brief's promised and actual times (ORD000266: 30 and 134 minutes).
scikit-learn 1.10 renamed some logistic-regression arguments (`alpha = 1/C`, `l1_ratio` for the penalty) and deprecated
`liblinear`, so the code uses those spellings and the `saga` solver for L1.

## Results summary

All numbers are copied from the reports; test sets are the 20 percent stratified hold-outs.

| Part | metric | value | source |
|---|---|---|---|
| B | champion | XGBoost tuned with RandomizedSearchCV (chosen by 5-fold CV average precision 0.4110) | modelling_report.md §5 |
| B | champion test ROC AUC / PR AUC | 0.7906 / 0.4767 | §5 |
| B | champion at RISK_THRESHOLD = 0.2: precision / recall / F1 | 0.3670 / 0.4706 / 0.4124 | §6 |
| B | test cost at 0.2 (FP INR 15, FN INR 120) | INR 6,435 (vs INR 8,175 at 0.5) | §6 |
| B | baseline v1 (logistic regression) test ROC AUC | 0.7934 | §4, registry |
| C | TF-IDF + logistic regression macro-F1 | 0.9499 | text_report.md §4 |
| C | MiniLM + MLP macro-F1 (used for routing) | 0.9778 | §5 |
| D | semantic retrieval, section chunks: hit@1 / hit@3 | 10/12 (83.3%) / 11/12 (91.7%) | rag_report.md §4 |
| D | semantic retrieval, fixed 200-char chunks: hit@1 / hit@3 | 10/12 (83.3%) / 11/12 (91.7%) | §4 |
| D | keyword baseline, section chunks: hit@1 / hit@3 | 5/12 (41.7%) / 8/12 (66.7%) | §4 |
| D | answer(): correct policy cited / out-of-scope refused / wrongly refused (MIN_SCORE 0.23) | 10/12 / 3/3 / 0 | §6 |
| E | scripted 12-turn session checks / scenarios matching | 5/5 / 8/8 | agent_report.md §5-6 |
| F | predict_one average / predict_batch per order (4,000 orders) | about 16 ms / about 0.01 ms | api_log.md |

## Model card

**Model**: refund-risk classifier `models/model_v2.pkl`, XGBoost (200 trees, depth 2, learning rate 0.05,
reg_lambda 10), trained on 3,200 orders from `data/processed/orders_model.csv` (41 features: delivery delay, rating,
order and customer attributes, one-hot city tier, cuisine, payment, weather, distance band and K-Means segment).
Decision threshold `RISK_THRESHOLD = 0.2`.

**Intended use**: rank delivered orders by the chance that the customer will ask for a refund, so care can act
proactively (a call, an apology, an automatic P01 credit check) and so risky orders get a human look (P12). It is a
prioritisation aid. It is **not** intended to reject refunds, to judge whether a refund is deserved, or to score
customers for anything other than care outreach.

**Data**: fully **synthetic** orders from `src/generate_data.py`; no real customers. The refund label was generated
from delay, restaurant rating, item count, payment mode and tenure, so the model learns that synthetic rule, not real
customer behaviour.

**Metrics** (800-order test set): ROC AUC 0.791, PR AUC 0.477; at threshold 0.2, precision 0.367, recall 0.471,
F1 0.412, test cost INR 6,435. 5-fold CV average precision 0.411 ± 0.050. The untuned logistic regression is
statistically tied (CV 0.413), which is expected because the synthetic label is itself logistic.

**Fairness** (city tier, test set, threshold 0.2): flagged share Metro 0.121 vs Tier-2 0.193 (gap 0.071); recall 0.448
vs 0.556 (gap 0.108); precision 0.390 vs 0.313 (gap 0.077). Tier-2 genuinely has more refunds (longer delays), and it
gets the *higher* recall; but Tier-2 has only 18 positive test orders, so one order moves its recall by about 5.6
points and the gaps are indicative only. Mitigation if they grow: per-tier thresholds chosen to equalise recall, or
re-weighting Tier-2 rows. Details: `docs/modelling_report.md` §8.

**Known limitations**: synthetic data; small positive class (85 test refunds); the threshold was chosen on the test
set (as the brief asks), so its cost is slightly optimistic, and the cost was still falling at 0.2; cleaning
statistics and segments use all rows (a stated simplification); delay features are only known after delivery, so
the model scores delivered orders, not orders at checkout; the agent's answers are only as good as retrieval (2 of
12 evaluation questions retrieve the wrong policy, and "price of gold" fools the similarity threshold).

**Human oversight rule**: the model never rejects a refund. Any order with risk at or above `RISK_THRESHOLD` must be
reviewed by a care executive before any automatic rejection or account action (policy P12), and any compensation
beyond the fixed P01 amounts needs a person's approval. In production, the agent's refusals and "No policy found" answers
should go to a human care queue (this repository only logs them in the trace).

## Monitoring and retraining

| signal | how it is measured | retraining / review trigger |
|---|---|---|
| Refund rate | weekly share of delivered orders with `refund_requested = 1` (training: 10.7 percent) | outside 8-13.5 percent for two consecutive weeks → retrain on the latest 90 days |
| Delivery-delay distribution | weekly mean and 90th percentile of `delay_min`; population stability index (PSI) against training | PSI > 0.2, or mean delay shifts by more than 5 minutes → retrain and re-check the threshold |
| Model quality on labelled feedback | weekly ROC AUC and recall at `RISK_THRESHOLD` once refund labels arrive | ROC AUC < 0.75 or recall < 0.40 for two weeks → retrain; re-run the cost table |
| Ticket category mix | weekly share of each `classify_ticket` category and mean confidence | any category share moves by more than 5 points, or mean confidence < 0.80 → relabel a sample and retrain the ticket classifier |
| Retrieval refusals | share of `/ask` answers that are "No policy found" and of top-1 scores just above `MIN_SCORE` | refusals > 15 percent, or after any edit to `policies.md` → rebuild the stores (`python scripts/report_part_d.py`) and re-run the 15-question check |
| Fairness gaps | monthly Metro vs Tier-2 flag share and recall | recall gap > 0.10 on at least 50 positives per group → apply per-tier thresholds and review |

## Versioning

* **Git** holds what is small and written by people: the code (`src/`, `app.py`, `scripts/`, `tests/`), the prompt,
  the reports, `requirements.txt`, the model registry and, because this brief asks for one self-contained repository,
  the small raw and processed data files and the serialized models.
* **A data-and-model version control system such as DVC** is where `data/raw`, `data/processed` and `models/` belong in
  production: the files are large or binary, change with every refresh or retraining, and Git diffs of them are
  meaningless. DVC keeps a small pointer file in Git with the content hash of each data and model version, stores the
  bytes in remote storage, and records the pipeline (generate → clean → features → train) so `dvc repro` rebuilds only
  what changed.
* **Why code alone cannot reproduce a model**: a trained model is a function of the code *and* the exact data it saw
  (plus library versions and seeds). The same `train.py` run on next month's orders produces different segments,
  different hyper-parameters and a different threshold. Without the exact data version (here `orders_model.csv` as
  committed, which the registry names) the model cannot be rebuilt or audited; this is why the registry records the
  training data file and why data must be versioned alongside code.

## Responsible AI checklist

| item | status | evidence |
|---|---|---|
| Data representativeness | **not met** (by design) | The data is synthetic (README Overview, data_audit.md). It covers ten cities, both tiers and all payment modes, but it cannot represent real customers; Tier-2 has only 817 orders. A real deployment must re-check on real data. |
| Missing data and outliers handled | met | data_audit.md §4: duplicates removed, median imputation justified, 410 high-value orders flagged not deleted; eda_findings.md (b) |
| Bias evaluated on all groups | met (for city tier) | modelling_report.md §8: demographic parity and equalized odds for Metro and Tier-2 with sample sizes; other groups (payment mode, membership) are listed as monitoring items above |
| Stability under cross-validation | met | modelling_report.md §4-5: 5-fold stratified CV mean and standard deviation for every model; train-vs-CV gaps reported |
| Explainability | met | modelling_report.md §7: L1/L2 coefficients, impurity and permutation importance; text_report.md errors with causes; the agent's rule table and per-step thoughts (agent_report.md §2) |
| Privacy | met | No real personal data (synthetic); no keys, tokens or passwords in the repository; the API runs on localhost only; memory is per session and kept in process memory only |
| Human oversight for high-risk decisions | met | Model card "Human oversight rule"; the agent flags orders at or above `RISK_THRESHOLD` for human review (P12) and never rejects refunds |
| Continuous monitoring | met (plan) | "Monitoring and retraining" above: six signals with concrete triggers; implementing the dashboards is outside this repository |
