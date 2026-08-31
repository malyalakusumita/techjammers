# Shopping Copilot — Conversational Search & Recommendations

TikTok TechJam 2026 — Conversational Search Challenge submission.

An AI shopping agent that plays a bounded (≤10-turn) guided-search
conversation against a 50,000-product Amazon catalog: on every turn it can
return up to 10 ranked product recommendations, ask one clarifying
question, or both — adapting its retrieval and dialog strategy as the
conversation reveals more about what the shopper wants.

## Project overview

Traditional keyword search treats a precise "black leather boots under $80"
query and a vague "just looking at boots" query identically. This agent
detects that difference on a continuous scale (not a hard switch) and
adapts:

- **Hybrid retrieval** — a SQLite FTS5 BM25 keyword index and an offline
  TF-IDF → Truncated SVD ("LSA") semantic index, fused with Reciprocal Rank
  Fusion, weighted by how specific the conversation has become so far.
- **Stateful dialog** — slot state (category, material, color, size,
  style, brand, budget, feature, use_case) persists and accumulates across
  turns, with abrupt "intent override" language ("actually, instead...")
  correctly overwriting rather than blending into prior constraints.
- **Proactive, information-gain-driven clarification** — the agent asks
  about whichever unfilled attribute is most likely to narrow the current
  candidate pool, prioritizing material/color (the most universally
  informative attributes for this catalog) before falling back to a
  generic follow-up.
- **Hedge every turn** — the agent always returns its current best-guess
  Top-10 alongside any clarifying question, since the API allows both
  together and a turn with no guess can never score a hit.

**Result: TechnicalScore 0.107 → 0.645 (≈6x the provided weak-BM25
baseline)** on the 200-session public development set, verified against the
organizer's unmodified `evaluator/local_evaluator.py`. Full breakdown in
[`ABLATION_STUDY.md`](./ABLATION_STUDY.md).

## Network access

**This submission requires no network access and no live credentials of
any kind.** No LLM API, hosted model, or external service is called at any
point in `reset()` or `respond()`. Retrieval (BM25 + offline TF-IDF/SVD),
ranking, dialog state, and clarification selection all run entirely
in-memory using `scikit-learn`, `numpy`, and the Python standard library.
The only one-time network use in this whole project was downloading the
competition catalog itself (`catalog.jsonl.gz`) during setup, before
scoring — the agent never fetches anything at runtime. It will run
correctly under a fully network-disabled official scoring environment.

## Setup and installation

Requires Python 3.10+.

```bash
git clone https://github.com/TechJam2026/techjam-conversational-search.git
cd techjam-conversational-search

# Download and unpack the real 50,000-product catalog
curl -sL -o data/catalog.jsonl.gz "https://github.com/TechJam2026/techjam-conversational-search/releases/download/participant-kit/catalog.jsonl.gz"
gzip -dk data/catalog.jsonl.gz

# Install dependencies (only scikit-learn + numpy beyond the standard library)
python3 -m pip install scikit-learn numpy
```

Then drop this submission's `starter/agent.py`, `starter/dialog.py`, and
`starter/retrieval.py` into the cloned repo's `starter/` folder (overwriting
the organizer's weak starter agent).

## Steps to reproduce results

```bash
python3 -m evaluator.local_evaluator
```

Builds the retrieval indexes (~90–120 seconds for 50,000 products), runs
all 200 public sessions, and writes `results.json` with top-line metrics,
a per-scenario (Buying / Browsing / Intent Override / Boundary) breakdown,
and a per-session hit/miss log.

Expected output (public dev set):

```
hit_rate_at_10: 0.82
mrr: 0.358
mttc: 4.63
recommended_technical_score: 0.645
```

## Reflection: limitations and what we'd improve with more time

- **No learned re-ranker.** The final ranking is score-fusion + hand-tuned
  boosting, not a model. A small local re-ranker (still no paid API
  required) over the fused top-50 candidates is the most likely next MRR
  gain without hurting recall.
- **Only material/color/brand/price/category are precomputed per product**
  for filtering and clarification scoring — style and use_case exist as
  extraction targets from user text but aren't indexed on the product
  side, so the clarifier can't yet reason about them the same way. Adding
  a lightweight keyword-tag index for these is a clear next step.
- **Boundary scenarios (10 of 200 public sessions) are the smallest,
  noisiest bucket** — a single session flipping moves that scenario's hit
  rate by 10 percentage points, so we're cautious about reading too much
  into small swings there and haven't specifically over-tuned for it.
- **The clarification-priority fix (material/color first) was found by
  tracing individual failing sessions**, not a general theory — it's a
  strong empirical result on this catalog and evaluator, and we'd want to
  validate it holds on the private 800-session set rather than assume it
  generalizes perfectly.
- **No UI was built**, per the problem statement's explicit UI/UX
  out-of-scope note — all iteration and demonstration is via the backend
  `Agent` API contract and the terminal evaluator output.

## Team member contributions


| Member | Contribution |
|---|---|
| Xaver Tan | Retrieval pipeline (`retrieval.py`) — hybrid keyword + semantic indexing |
| Ako Romy, Malyala Kusumita | Dialog state & clarification logic (`dialog.py`) |
| Carlyn Goh | Agent orchestration, evaluation-driven debugging, write-up |

## Files

```
starter/agent.py        Orchestrator: routing, retrieval fusion, turn logic
starter/dialog.py        Slot state, intent-override detection, clarification choice
starter/retrieval.py     BM25 + offline semantic (TF-IDF/SVD) indexes, attribute lookup
ABLATION_STUDY.md         Component-by-component score breakdown, all real evaluator runs
DEVPOST.md                Devpost project description draft
```
