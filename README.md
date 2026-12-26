# RouteLLM: a scaled-down local implementation

A working prototype of the **Matrix Factorization (MF) router** from
*RouteLLM: Learning to Route LLMs with Preference Data* (Ong et al., ICLR 2025, arXiv 2406.18665v4).
It runs on one laptop with an 8 GB GPU, using only free models and data.

A router reads each query *before* any answer is generated and decides whether a cheap, weak LLM is good enough or an
expensive, strong LLM is needed. This project trains such a router on real preference data, connects it to two local LLMs,
and measures the trade-off between quality and cost. It does **not** claim to reproduce the paper's exact numbers.

## Contents

1. [Summary of findings](#1-summary-of-findings)
2. [Running it](#2-running-it)
3. [What the paper proposes](#3-what-the-paper-proposes)
4. [How we implemented it](#4-how-we-implemented-it)
5. [How this differs from the paper](#5-how-this-differs-from-the-paper)
6. [Results and comparison](#6-results-and-comparison)
7. [Loopholes and weaknesses we found](#7-loopholes-and-weaknesses-we-found)
8. [What can and cannot be claimed](#8-what-can-and-cannot-be-claimed)
9. [Next steps](#9-next-steps)
10. [Project layout and licences](#10-project-layout-and-licences)

---

## 1. Summary of findings

APGR is the paper's overall routing score: **0.5 equals random routing**, higher is better.

| Test | Model pair | App router APGR (95% interval) | Verdict |
|---|---|---|---|
| MT Bench (open-ended chat, n=74) | GPT-4 / Mixtral | **0.741** (0.650-0.811) | Clearly better than random |
| GSM8K (maths, n=1,303) | GPT-4 / Mixtral | 0.546 (0.501-0.587) | Slightly better than random, worse than sorting by prompt length |
| MMLU (multiple choice, n=13,078) | GPT-4 / Mixtral | 0.472 (0.453-0.493) | Slightly worse than random |
| MMLU (n=1,843) | Our Qwen 3B / 0.5B | 0.480 (0.442-0.514) | Same as random |
| GSM8K (n=494) | Our Qwen 3B / 0.5B | 0.495 (0.466-0.522) | Same as random |

- **The method works on chat.** With 17.6% of calls going to GPT-4, the router recovers half of the quality gap between
  Mixtral and GPT-4. Random routing needs about 51%.
- **Two of the paper's main claims did not carry over.** Adding judge data did not improve chat routing, and adding a small
  set of gold labels did not improve MMLU routing. Our setup differs from the paper's in ways that could explain both
  ([Section 6.2](#62-direct-comparison-with-the-papers-mf-router)).
- **We found no routing benefit for our own two local models.** A second training round with 2,578 in-domain labels did not change that.
- **The most important loopholes** ([Section 7](#7-loopholes-and-weaknesses-we-found)):
  1. Sending the longest prompts to the strong model, with no training at all, beats our router on GSM8K and MMLU with GPT-4/Mixtral.
  2. The chat result depends on how the judge's 1-5 score is turned into a winner. One plausible reading reduces it to chance level.
  3. A threshold set to send 50% of chat queries to the strong model sends 99% of benchmark questions there.

---

## 2. Running it

    scripts/setup.sh          # once, on a new machine (about 3 GB of downloads)
    scripts/run_app.sh        # then open http://127.0.0.1:8000
    scripts/servers.sh stop   # frees the GPU

The trained routers are in `checkpoints/`, so the app works without retraining. Every decision is saved to `logs/decisions.jsonl`.

To rebuild everything:

    scripts/servers.sh start
    .venv/bin/python scripts/prepare_data.py            # preference pairs + 157k embeddings
    .venv/bin/python scripts/run_local_llms.py gold     # then: mmlu, gsm8k (evaluation only)
    .venv/bin/python scripts/make_gold.py
    .venv/bin/python scripts/train.py arena_judge_gold  # also: arena, arena_judge, arena_gold
    .venv/bin/python scripts/evaluate.py                # writes results/ (round 1 is archived in results/round1/)
    .venv/bin/python -m pytest tests

Second training round:

    .venv/bin/python scripts/run_local_llms.py mmlu_train    # then gsm8k_train
    .venv/bin/python scripts/train_indomain.py prepare       # then: train --share 0.5 (also 0.02, 0.1, 0.3), select

Diagnostics quoted in this document:

    .venv/bin/python scripts/check_robustness.py baselines
    .venv/bin/python scripts/check_robustness.py retrain --variant arena --seed 1      # also --judge-cut 2 or 4
    .venv/bin/python scripts/check_ties.py
    .venv/bin/python scripts/check_gold_signal.py

Developed on an i9-13900H, 32 GB RAM and an RTX 4060 Laptop GPU (8 GB), with Python 3.14. The three model servers use about 3.5 GB of GPU memory.
`setup.sh` has not been tested on a fresh machine.

---

## 3. What the paper proposes

**The problem.** Given a strong model and a weak model, choose one per query so that quality stays high and few calls go to the strong one.

**The method** has two parts:

1. A **win prediction model** estimates `P(strong wins | query)` from preference data: records of which of two models gave the better answer (Eq. 1).
2. A **threshold α** turns this into a decision: use the strong model if `P >= α`, otherwise the weak one (Eq. 2). A higher α means lower cost.

**Training data** in the paper:

| Name | What it is |
|---|---|
| `D_arena` | 80k human votes from Chatbot Arena; 65k after removing short prompts |
| `D_judge` | About 120k GPT-4/Mixtral comparisons labelled by GPT-4 (cost about $700) |
| `D_gold` | About 1,500 MMLU validation questions, labelled by checking which model was correct |

**Four router types** are compared: similarity-weighted ranking, matrix factorization, a BERT classifier and a Llama 3 8B classifier.

**Metrics** (Section 3.2 of the paper):

| Metric | Meaning |
|---|---|
| PGR | Share of the weak-to-strong quality gap that the router recovers |
| APGR | PGR averaged over all cost levels. Random routing scores 0.5 |
| CPT(x%) | Share of strong calls needed to reach a PGR of x%. Lower is better. Random needs about x% |

**Headline claims:** over 2x cost savings, large gains from data augmentation, and routers that work on new model pairs without retraining.

---

## 4. How we implemented it

    query -> local embedding -> MF router -> P(strong wins | q) -> P >= α ? -> strong or weak LLM -> answer + log

### 4.1 Models

| Role | Model | Served by |
|---|---|---|
| Strong LLM | Qwen2.5-3B-Instruct, 4-bit (Q4_K_M) | llama.cpp, port 8092 |
| Weak LLM | Qwen2.5-0.5B-Instruct, 4-bit (Q4_K_M) | llama.cpp, port 8091 |
| Query embedding | bge-base-en-v1.5, 768 dimensions | llama.cpp, port 8090 |

### 4.2 Preference data (`scripts/prepare_data.py`, `scripts/make_gold.py`)

| Set | Training pairs | How it was built |
|---|---|---|
| arena | 32,869 | Public 55k release. 57,477 battles, 55,372 with at least 16 characters, 38,251 after dropping ties. About 5,000 unique prompts held out for validation |
| judge | 109,101 | Labels released by the RouteLLM authors. A Mixtral score of 4-5 counts as a weak win, 1-3 as a strong win. 10,000 more for validation |
| gold | 603 | Both local LLMs answered 1,529 unique MMLU validation questions. We keep those that exactly one got right: 477 strong wins and 126 weak wins |

### 4.3 The router (`router/mf.py`)

    δ(M, q)        = w2 · (v_M ⊙ W1 v_q)                      score of model M on query q       (Eq. 12)
    P(win_s | q)   = sigmoid(δ(M_strong, q) − δ(M_weak, q))   chance that the strong model wins (Eq. 11)

- `v_M` is a learned 128-dimensional vector for each of the 64 arena models, L2-normalised.
- `v_q` is the frozen query embedding, `W1` projects it to 128 dimensions, and `w2` gives the final score.
- There are 106,624 trainable parameters. As in the official code, there are no bias terms.

### 4.4 Training (`scripts/train.py`)

- Loss: `softplus(−(δ_winner − δ_loser))`, which is the negative log-likelihood of Eq. 1.
- The paper's settings: Adam, learning rate 3e-4, weight decay 1e-5, batch size 64.
- Up to 30 epochs. The epoch and the input noise (0 or 0.03) are chosen by validation loss on preference data, **never on a benchmark**.
- Four variants were trained to separate the effect of each data source: `arena`, `arena_judge`, `arena_gold` and `arena_judge_gold`.
- Gold labels are repeated 5 times when combined with judge data, so that they form about 2% of training, similar to the paper.

The `arena_judge` router predicts held-out preferences with 78.8% accuracy (log loss 0.457). A model that ignores the query
reaches 74.9% (0.509). The router therefore learns something real from the query text, but most of its accuracy comes from
knowing which model usually wins.

### 4.5 Routing and the app (`router/pipeline.py`, `app/`)

- The app uses `arena_judge_gold`. It shows the predicted probability, the threshold and the chosen model, then streams the answer.
- The slider sets α by quantile: "50%" is the α that sends half of held-out arena queries to the strong model.
- A routing decision took 15-52 ms in the saved log, including the embedding.
- The router scores queries with the **GPT-4 and Mixtral** vectors and applies the result to the Qwen pair, following the paper's Section 5.2.

### 4.6 Evaluation (`scripts/evaluate.py`, `router/metrics.py`)

- **The paper's model pair:** we score our routers on the authors' cached GPT-4 and Mixtral results for MT Bench, GSM8K and MMLU.
  This allows a comparison with the paper at no cost.
- **Our model pair:** both Qwen models answered 500 GSM8K and 2,000 MMLU test questions (1,997 unique).
- APGR and CPT are computed at every possible number of strong calls. Intervals come from 500 bootstrap samples, and the random baseline from 200 random routers.
- Evaluation prompts with cosine similarity of at least 0.95 to any training prompt are removed (the paper's Appendix B).

### 4.7 Project requirements

| Requirement | Status |
|---|---|
| Train on preference-labelled data | Done, about 142,000 comparisons plus gold labels |
| Matrix Factorization, embeddings, win probability, α threshold | Done |
| Two local LLMs, automatic routing, real responses, decision log | Done |
| Demo interface and graphs | Done |
| Evaluate routing performance and cost | Done |
| Evaluate answer quality | Done for MMLU and GSM8K. **Not measured for open-ended chat with the local pair**, which needs a judge model |
| Zero spending | Done |

---

## 5. How this differs from the paper

### 5.1 Kept the same

The learning objective, the MF scoring function, the threshold rule, the optimiser settings, the three data sources, the three
benchmarks, the metrics, the 16-character filter and the 0.95 contamination rule.

### 5.2 Changed

"Effect" is our judgement of how much each change could move the results.

| Aspect | Paper | Here | Reason | Effect |
|---|---|---|---|---|
| Strong / weak LLM | GPT-4-1106 / Mixtral-8x7B | Qwen2.5-3B / Qwen2.5-0.5B, 4-bit | No budget, 8 GB GPU | **High** for local results, none for GPT-4/Mixtral results |
| Embedding | text-embedding-3-small (paid) | bge-base-en-v1.5: English-focused, 512-token limit | Free and local | **High.** It is the router's only view of the query |
| Gold label source | GPT-4 / Mixtral answers, about 1,500 questions | Qwen 3B / 0.5B answers, 603 labels after ties | No GPT-4 access | **High** for MMLU ([7.6](#76-our-gold-labels-describe-the-wrong-models)) |
| Judge label rule | Not specified for the released scores | Score 1-3 = strong win, 4-5 = weak win | Our interpretation | **High** ([7.2](#72-the-chat-result-depends-on-how-judge-scores-are-read)) |
| Arena data | 80k battles, 65k used | 57k public battles, 38k used after dropping ties | Public version | Medium |
| Conversation context | Not specified | First user turn only | Simplicity | Low to medium |
| Epochs | About 10 | Up to 30, best by validation loss | Loss was still falling at 10 | Low |
| Bias term in Eq. 12 | Present | Absent | Follows the official code | Low |
| Benchmark prompts | 5-shot MMLU, 8-shot GSM8K | Zero-shot for the local LLMs | Speed | Affects local scores only |
| APGR calculation | 10 cost levels | Every cost level | More exact | Low |

### 5.3 Left out

- The other three routers (similarity-weighted, BERT, Llama 3 8B).
- The Claude 3 and Llama 3.1 transfer tests (paper's Table 4). Our Qwen test follows the same idea on different benchmarks.
- The commercial router comparison (Appendix E) and the throughput and hosting-cost study (Table 7).

### 5.4 Added

- Bootstrap intervals for every router, a prompt-length baseline and an oracle.
- Repeated training with different random seeds, and a sensitivity test for the judge labels.
- A second training round with in-domain labels, and an analysis of ties.

---

## 6. Results and comparison

![Quality against share of strong calls](results/round1/quality_vs_cost.png)

The dashed line is random routing. A useful router stays above it.

### 6.1 All variants (APGR)

| Evaluation | arena | arena+judge | arena+gold | arena+judge+gold (app) |
|---|---|---|---|---|
| MT Bench, GPT-4/Mixtral | **0.785** (0.663-0.930) | 0.732 (0.638-0.800) | 0.684 (0.550-0.840) | 0.741 (0.650-0.811) |
| GSM8K, GPT-4/Mixtral | 0.536 (0.500-0.573) | 0.529 (0.488-0.569) | 0.535 (0.497-0.570) | **0.546** (0.501-0.587) |
| MMLU, GPT-4/Mixtral | **0.543** (0.522-0.562) | 0.472 (0.452-0.493) | 0.526 (0.506-0.546) | 0.472 (0.453-0.493) |
| MMLU, local pair | 0.498 (0.466-0.528) | 0.468 (0.435-0.501) | **0.519** (0.485-0.552) | 0.480 (0.442-0.514) |
| GSM8K, local pair | **0.507** (0.476-0.539) | 0.502 (0.473-0.529) | 0.497 (0.465-0.529) | 0.495 (0.466-0.522) |

Bold marks the highest value in a row, not a significant win. On MT Bench and GSM8K the intervals overlap heavily, so these
variants should not be ranked. CPT values are in `results/round1/metrics.csv`.

### 6.2 Direct comparison with the paper's MF router

Both columns use the GPT-4/Mixtral pair. CPT is the percentage of calls sent to GPT-4, so lower is better.

| Benchmark | Training data | Paper APGR | **Our APGR** | Paper CPT50 / CPT80 | **Our CPT50 / CPT80** |
|---|---|---|---|---|---|
| MT Bench | arena | 0.580 | **0.785** | 25.3 / 74.3 | **21.6 / 41.9** |
| MT Bench | arena + judge | 0.802 | **0.732** | 13.4 / 31.3 | **23.0 / 41.9** |
| GSM8K | arena | 0.475 | **0.536** | 53.6 / 85.2 | **42.4 / 82.0** |
| GSM8K | arena + judge | 0.565 | **0.529** | 38.8 / 72.6 | **47.1 / 76.4** |
| MMLU | arena | 0.524 | **0.543** | 45.0 / 76.9 | **45.1 / 77.0** |
| MMLU | arena + gold | 0.597 | **0.526** | 35.5 / 71.4 | **47.7 / 76.8** |

**What agrees with the paper**

- The router clearly beats random on MT Bench.
- With arena data alone, GSM8K and MMLU are close to random. Our arena-only MMLU result nearly matches the paper's.

**What does not agree**

| Effect on APGR | Paper | Ours |
|---|---|---|
| Adding judge data, MT Bench | +0.222 | −0.053 (not significant; paired interval −0.20 to +0.07) |
| Adding judge data, GSM8K | +0.090 | −0.007 (not significant; −0.05 to +0.04) |
| Adding gold data, MMLU | +0.073 | −0.017 |

Our baseline is higher than the paper's and our augmented routers are lower, so **augmentation gave no gain here**.
Likely reasons, none of which we have isolated:

- *Judge data:* a different embedding model, and our own rule for converting scores into winners.
- *Gold data:* our labels come from Qwen models, not from the GPT-4/Mixtral pair being tested. This is therefore not a fair test of the paper's gold claim.
- *Test size:* on 74 chat questions, differences of this size are within noise.

### 6.3 Open-ended chat (MT Bench)

| Share of the quality gap recovered | GPT-4 calls, ours | GPT-4 calls, random | Resulting score, as a share of GPT-4's | Cost, as a share of all-GPT-4 |
|---|---|---|---|---|
| 50% | 17.6% | 51.0% | 95% | 18% |
| 80% | 35.1% | 79.3% | 98% | 36% |

Mixtral alone already scores 8.26 against GPT-4's 9.21, about 90%. High "percent of GPT-4 quality" figures therefore
sound better than they are, both here and in the paper. Cost uses the paper's Appendix D prices and assumes that every query has the same number of tokens.

### 6.4 Cost-saving ratio (the paper's Table 6 definition)

Strong calls needed by random routing, divided by strong calls needed by the router. Above 1 is a saving. The paper reports its best router for each benchmark.

| Benchmark | Paper, CPT50 / CPT80 | Our app router | Our arena-only router |
|---|---|---|---|
| MT Bench | 3.66 / 2.49 | 2.90 / 2.26 | 2.36 / 1.89 |
| MMLU | 1.41 / 1.14 | 0.91 / 0.97 | 1.11 / 1.04 |
| GSM8K | 1.49 / 1.27 | 1.13 / 1.12 | 1.18 / 0.98 |

### 6.5 Our local pair

| Test | Weak (0.5B) | Strong (3B) | Half the calls to strong, chosen by the app router | Half, chosen at random |
|---|---|---|---|---|
| MMLU | 40.3% | 64.5% | 52.4% | 52.4% |
| GSM8K | 40.9% | 83.2% | 61.3% | 62.0% |

The strong model is much better, so there is a gap worth routing over, but the router does not find the right questions.
During development the weak model generated about 260 tokens/s and the strong one about 97, so a strong token costs about 2.7 times as much GPU time.

### 6.6 Second training round

The paper recommends adding in-domain data when a router is near random. We did this:

- Both local models answered about 5,000 more MMLU questions and 1,200 GSM8K training questions. With the original gold set this gave
  2,578 training and 455 validation labels.
- In-domain shares of 2, 10, 30 and 50% were compared on validation labels only. The 50% version won and was tested once.

| Evaluation (APGR) | App router | Round 2 router |
|---|---|---|
| MMLU, local pair (n=1,814) | 0.482 | 0.492 (0.459-0.522) |
| GSM8K, local pair | 0.495 | 0.494 (0.462-0.524) |
| MT Bench, GPT-4/Mixtral | 0.741 | 0.665 (0.562-0.753) |

There was no measurable local gain and the chat score was lower, so **the app keeps the first router**. The new MMLU training questions come from
the MMLU test pool, outside our evaluation sample. The GPT-4/Mixtral MMLU evaluation therefore shrinks to 11,079 questions in
`results/metrics.csv`. The main results are in `results/round1/`.

### 6.7 Does the result depend on the random seed?

Each router was retrained with four more seeds. Values are APGR, listing the original first.

| Variant | MT Bench | GSM8K | MMLU |
|---|---|---|---|
| arena | 0.785, 0.764, 0.798, 0.724, 0.698 | 0.536, 0.526, 0.521, 0.539, 0.539 | 0.543, 0.553, 0.559, 0.555, 0.554 |
| arena+judge+gold (app) | 0.741, 0.751, 0.731, 0.734, 0.737 | 0.546, 0.538, 0.539, 0.542, 0.542 | 0.472, 0.473, 0.473, 0.473, 0.475 |

The app router is stable. The arena-only chat score moves by 0.10 between seeds, so its apparent lead over the app router is not reliable.

---

## 7. Loopholes and weaknesses we found

Sections 7.1-7.5 concern the method or its evaluation. We measured them on our implementation, so they are **not proof that the
paper's own routers have the same problem**. Sections 7.6-7.9 concern our scaled-down version, and 7.10 lists gaps in the paper itself.

### 7.1 A trivial rule beats the trained router on two benchmarks

The paper's only non-commercial baseline is random routing. We added one that needs no training: **send the longest prompts to the strong model.**

| Evaluation | Prompt length | App router | App minus length (95% interval) |
|---|---|---|---|
| MT Bench, GPT-4/Mixtral | 0.530 | **0.741** | +0.08 to +0.38 |
| GSM8K, GPT-4/Mixtral | **0.597** | 0.546 | −0.10 to −0.00 |
| MMLU, GPT-4/Mixtral | **0.578** | 0.472 | −0.14 to −0.07 |
| MMLU, local pair | 0.497 | 0.480 | −0.07 to +0.04 |
| GSM8K, local pair | **0.539** | 0.495 | −0.08 to −0.00 |

On GSM8K, prompt length (0.597) also scores above the paper's own MF router (0.565), although the filtered question sets are not identical.
On chat, length is close to chance and the trained router is clearly better, so the router does learn more than length there.
**Beating random is a low bar.** Simple baselines should be reported too.

### 7.2 The chat result depends on how judge scores are read

The released judge data gives Mixtral a score from 1 to 5. We did not find a definition of which scores count as a win. Retraining `arena_judge` with other cut-offs:

| Score that counts as a strong win | Strong wins in the judge data | MT Bench | GSM8K | MMLU |
|---|---|---|---|---|
| 1-2 | 9% | 0.778 | 0.531 | 0.473 |
| **1-3 (used here)** | 14% | 0.732 | 0.529 | 0.472 |
| 1-4 | 31% | **0.519** | 0.534 | 0.484 |

Counting a 4 as "GPT-4 was better" removes almost all of the chat gain. We chose 1-3 before evaluating, but this
undocumented choice matters more than the random seed. Each alternative was trained once.

### 7.3 The threshold does not transfer between types of query

APGR and CPT assume the ideal α is known for each test set. A deployed router has to fix α in advance.
With α set to send **50%** of arena chat queries to the strong model:

| Test set | Actually sent to the strong model by the app router |
|---|---|
| MT Bench | 66% |
| GSM8K, GPT-4/Mixtral | 99% |
| MMLU, GPT-4/Mixtral | 99% |
| MMLU, local pair | 99% |
| GSM8K, local pair | 99% |

Quality stays high, but nearly all of the cost saving disappears. α must be recalibrated for the traffic it will see, and a good APGR does not reveal this problem.

### 7.4 The router never learns when the choice does not matter

The paper defines three outcomes: strong wins, tie, weak wins. MF training, including the official code, **drops ties**.
Ties are the majority on four of our five test sets:

| Test set | Models score the same | Strong better | Weak better |
|---|---|---|---|
| MT Bench, GPT-4/Mixtral | 38% | 51% | 11% |
| GSM8K, GPT-4/Mixtral | 64% | 29% | 7% |
| MMLU, GPT-4/Mixtral | 78% | 16% | 5% |
| MMLU, local pair | 60% | 32% | 8% |
| GSM8K, local pair | 54% | 44% | 2% |

A tie is exactly when the weak model should be used, because it gives the same quality for less. On the local pair, our router separates
ties from questions that matter at chance level (AUC 0.51). The objective is therefore misaligned with the goal: it learns
*who wins when there is a winner*, not *whether paying more helps*.

### 7.5 For a fixed model pair, the router is a single linear direction

With the pair fixed, Eq. 11-12 reduce to `sigmoid(c · v_q)` for one constant vector `c`. We confirmed this numerically
(largest difference 2e-7). Three consequences follow:

- All ability to judge difficulty has to be present already in the frozen embedding. Embeddings mainly describe topic, not difficulty.
- The router cannot represent "short *or* very technical" style rules.
- Routing a new pair without retraining gives **exactly the same ranking of queries** whatever the new models are. It cannot adapt to
  their strengths. Our app does this with the Qwen models, and so did the paper with Claude and Llama.

### 7.6 Our gold labels describe the wrong models

The gold labels record whether *Qwen 3B* beats *Qwen 0.5B*, but they train the vectors of *GPT-4* and *Mixtral*, because Qwen2.5 is not among
the 64 arena models. The two pairs need not fail on the same questions. This makes our `+gold` variants weaker than the paper's design on the
GPT-4/Mixtral tests. The signal is also small: a classifier trained directly on these 603 labels reaches only 0.576 AUC in cross-validation (0.5 is chance).

### 7.7 The GSM8K training labels do not look like the test

| | GSM8K train | GSM8K test |
|---|---|---|
| Qwen 0.5B correct | 55.0% | 41.2% |
| Qwen 3B correct | 89.2% | 83.4% |

Both models do significantly better on the training questions. The likely explanation is that Qwen saw this public training set, but we
cannot prove it. Labels made from it understate how often the weak model fails. In addition, the weak model alone is right on only 2% of
GSM8K questions, so round 2 had very few examples of "use the weak model".

### 7.8 The contamination filter is sensitive to the embedding and to templates

- A 0.95 cut-off means different things for different embedding models. The paper chose it for OpenAI's, and we applied it to bge.
- Of the 964 MMLU questions we removed, 943 matched our gold set, and **854 of those come from one subject, `moral_scenarios`** (895 questions).
  They share a fixed template rather than the same content. Our MMLU score therefore almost excludes one subject.
- The filter does not cover the preference validation data: 195 of 5,000 arena validation prompts also appear in the judge training set, and 105 of
  10,000 judge validation prompts appear in arena training. This could make validation scores slightly optimistic. Benchmark results are unaffected.

### 7.9 Other limits of this version

- **Local chat quality is unmeasured.** The positive result is for GPT-4/Mixtral only. The app has not been shown to save cost at equal quality on its own two models.
- **MT Bench is small and simplified.** It has 80 questions with two turns each. We route on the first turn but use the average score of both.
- **One choice followed a test result.** The 5x gold weight was set after seeing the GPT-4/Mixtral MMLU result, though before any local MMLU result.
- **A discarded run.** Our first GSM8K prompt made the 0.5B model skip its reasoning (12.8% correct). Both models were rerun with Qwen's
  recommended prompt (41.2% and 83.4%). Prompt wording alone can change which model looks "weak".
- **Not fully deterministic.** Four MMLU questions got a different result when the strong model repeated them, even at temperature 0. The app itself uses temperature 0.7.
- **Visible mistakes.** "Prove that the square root of 2 is irrational" goes to the weak model at the default α.
- **Long or non-English queries** are poorly served: text beyond 512 tokens is cut off, and the embedding model is English-focused.
- **Privacy.** `logs/decisions.jsonl` stores full queries and answers in plain text. The app has no login and should stay on `127.0.0.1`.

### 7.10 Gaps in the paper itself

- **"Over 2x savings" applies to chat only.** The paper's Table 6 shows 3.66x on MT Bench, but 1.41x on MMLU and 1.49x on GSM8K. These ratios are
  against random routing, not against using GPT-4 for everything.
- **"Without sacrificing quality" is generous.** The headline ratios are at CPT(50%), where half of the quality gap is still lost. The paper lists this as 87-95% of GPT-4 quality.
- **Little uncertainty is reported.** Intervals are given for the random baseline but not for the trained routers, even on the small MT Bench set.
- **Similarity does not fully explain performance.** The paper links higher benchmark-dataset similarity to better routing. In our runs, adding judge
  data raised MMLU similarity from 0.698 to 0.743 while APGR fell from 0.543 to 0.472. The ordering of benchmarks on arena data did match the
  paper's (MT Bench, then GSM8K, then MMLU).
- **Eq. 8 is ambiguous.** Averaging at 10%, 20%, ... 100% of calls gives random routing 0.55, not 0.50, and would raise our chat score from 0.741 to 0.791.
  The official code uses trapezoidal integration, as we do.
- **Text and code differ.** Eq. 12 has a bias term that the official code omits. The code also adds noise to the embeddings during training, which the paper does not mention.
- **Cost counts calls, not tokens.** Hard queries usually need longer answers, so routing them to the expensive model may cost more than the call share suggests.

---

## 8. What can and cannot be claimed

**Supported by our evidence**

- This is a genuine MF router trained on real preference data, with no random or hard-coded decisions.
- It clearly beats both random routing and a prompt-length rule on MT Bench with the paper's model pair, and the app router's result is stable across five seeds.
- The complete system works locally at zero cost.

**Not supported**

- That we reproduced the paper's results, or its gains from data augmentation.
- That routing between our two local models saves cost without losing quality.
- That the router is useful for maths or multiple-choice questions.
- That the paper is wrong where our numbers differ. Our embedding model, labels and data size are different.

---

## 9. Next steps

In order of expected value:

1. **Train on ties.** Predict "does the strong model give a better answer?" with ties counted as "no". This targets the problem in 7.4 directly, but departs from the paper's MF method.
2. **Add simple features** such as prompt length, and report the length baseline with every result.
3. **Calibrate α per query type**, or on a sample of real traffic.
4. **Measure local chat quality** with a free local judge model. This is the likeliest place for a positive local result, although a small judge is less reliable than GPT-4.
5. **Try a stronger embedding model**, to test how much of the gap to the paper it explains.

---

## 10. Project layout and licences

| Path | Contents |
|---|---|
| `router/` | MF model, embeddings, metrics, LLM client, routing pipeline |
| `scripts/` | Setup, servers, data preparation, training, evaluation, diagnostics |
| `app/` | FastAPI server and web page |
| `checkpoints/` | Trained routers with their settings |
| `results/round1/` | **Main results** (table, JSON and chart) |
| `results/` | Evaluation including the round 2 router |
| `results/robustness/` | Baselines, threshold transfer, seeds and judge-label tests from Section 7 |
| `data/official/` | The authors' cached GPT-4/Mixtral results |
| `tests/` | 6 unit tests, all passing |

This project's own code is under the MIT licence (`LICENSE`). Third-party material keeps its own licence:

RouteLLM material (`data/official/` and the model table in `router/model_ids.py`): Apache-2.0, see `data/official/LICENSE-RouteLLM`. Qwen2.5-0.5B: Apache-2.0. Qwen2.5-3B: Qwen Research licence, **non-commercial use only**.
Check each dataset's page before redistributing data.

**Reference:** I. Ong, A. Almahairi, V. Wu, W.-L. Chiang, T. Wu, J. E. Gonzalez, M. W. Kadous, I. Stoica.
*RouteLLM: Learning to Route LLMs with Preference Data.* ICLR 2025. arXiv:2406.18665.
