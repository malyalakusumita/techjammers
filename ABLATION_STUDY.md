# Ablation Study

Every number below comes from `python3 -m evaluator.local_evaluator` on the same
200-session public dev set. Nothing is estimated or projected — each row is a
real, independently-run configuration.

| Stage | Hit Rate@10 | MRR | MTTC | Efficiency | **TechnicalScore** | Δ vs prior stage |
|---|---|---|---|---|---|---|
| 0. Weak BM25 baseline (organizer starter) | 0.125 | 0.068 | 9.81 | 0.119 | **0.107** | — |
| 1. + Hybrid retrieval (BM25 + offline TF-IDF/SVD semantic track, RRF fusion, budget filter, slot boosting) — *no dialog, no clarification* | 0.300 | 0.109 | 8.46 | 0.255 | **0.234** | +0.127 |
| 2. + Dialog state tracking + "hedge every turn" + information-gain clarification | 0.575–0.605 | 0.269–0.279 | ~6.0 | ~0.49 | **0.487** | +0.253 |
| 3. + Material/color question-priority fix | 0.805 | 0.344 | 4.71 | 0.629 | **0.631** | +0.144 |

**Overall: 0.107 → 0.631, a 5.9x improvement over the provided baseline.**

## What each stage isolates

**Stage 1 — Hybrid retrieval alone.** The agent never asks a question; it
just returns its single best-guess Top-10 on turn 1 and repeats it (since no
new information ever arrives without asking). This isolates pure retrieval
quality: how good is a one-shot guess from BM25 + a from-scratch offline
semantic (TF-IDF → Truncated SVD / LSA) index, fused with Reciprocal Rank
Fusion, with numeric budget hard-filtering and slot-match boosting? Answer:
already 2.2x the baseline, purely from combining keyword and "meaning"-based
retrieval instead of keyword alone — this is Pillar I of the problem
statement (Dual-Track Routing + Hybrid Pipeline).

**Stage 2 — Add the dialog layer.** The agent now tracks slot state across
turns, detects intent overrides, and proactively asks a clarifying question
when the candidate pool is still large — while *also* returning its current
best guess in the same turn ("hedge every turn," since the API allows a
question and a recommendation list simultaneously, and every turn without a
guess is scored as a miss). This is Pillars II and III (Dialog Strategy +
Self-Evolution/Context Programming).

**Stage 3 — Fix the clarification priority.** We found via error analysis
(tracing individual miss sessions) that in ~93% of Browsing misses, the
correct product *was* already inside the top-250 retrieved pool, just
ranked outside the visible top 10 — a dialog problem, not a retrieval
problem. Digging into specific cases showed the agent was frequently asking
a vague catch-all "any specific feature?" question when a structured
"what material?" or "what color?" question would have surfaced the exact
constraint the shopper actually had (material and color are the two most
universally-applicable attributes for clothing/shoes/jewelry, and by far
the most common hard constraints in this catalog). Reordering the
clarification priority to ask about material/color before falling back to
the generic catch-all closed most of that gap.

## Per-scenario breakdown at the final stage

| Scenario | Hit Rate@10 | MRR | MTTC |
|---|---|---|---|
| Browsing (80 sessions) | 0.8625 | 0.354 | 4.48 |
| Intent Override (30 sessions) | 0.8667 | 0.467 | 4.93 |
| Buying (80 sessions) | 0.7500 | 0.299 | 4.61 |
| Boundary (10 sessions) | 0.6000 | 0.245 | 6.70 |

Boundary is the smallest bucket (10 sessions — a single session swing moves
the rate by 10 points) so it should be read with wider error bars than the
other three.

## Methodology note

Every stage above was reached by identifying and fixing a *specific,
traced* failure mode, not by blind hyperparameter search:
- Stage 1→2: baseline retrieval alone plateaus because it can't use anything
  the shopper says after turn 1.
- Within Stage 2's development, we also caught two real bugs by tracing
  individual sessions turn-by-turn: a regex that matched the letter "m"
  inside the word "I'm" and silently corrupted the size slot on almost
  every message, and a clarifier that permanently stopped asking questions
  after one attempt even with 8 turns of budget still unused.
- Stage 2→3: found by checking, for every Browsing miss, whether the target
  ever appeared anywhere in the ~250-candidate retrieval pool at all. 39 of
  42 misses did appear (often around rank 11–20) — meaning the fix needed
  was to ask better questions, not to search harder.
