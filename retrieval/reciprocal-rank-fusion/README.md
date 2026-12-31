# Reciprocal Rank Fusion (RRF)

**Status** — [V5 is frozen as an exploratory milestone](LITERATURE_REVIEW.md) at `d4d6e42` (local tag `v5-exploratory`). The review covers prior work, limitations and open questions.

[V6 research hypotheses and experimental protocol](V6_PROTOCOL.md) are frozen locally before implementation. Verify the protocol with `sha256sum -c V6_PROTOCOL.sha256` from this directory.

[V6 development results and reproduction instructions](V6_DEVELOPMENT.md) cover the three development collections only. See the [implementation addendum](V6_ADDENDUM.md) for tie rules and transfer diagnostics.

[V6 confirmation engineering](V6_CONFIRMATION.md) documents the isolated fitter, GPU preflight and evaluation gate.

**Original paper:** Gordon V. Cormack, Charles L. A. Clarke, and Stefan Büttcher. *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*, SIGIR 2009. [Paper](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf) · [DOI](https://doi.org/10.1145/1571941.1572114).

## Research question

When does combining different ranked lists with RRF improve relevance compared with each individual ranker?

## Experiment setup

- **Dataset:** 15 documents (`D1`–`D15`) and 5 queries (`Q1`–`Q5`) with binary relevance judgments in [dataset.py](dataset.py).
- **Rankers:**
  - TF-IDF cosine similarity via `scikit-learn` ([tfidf_retrieval.py](tfidf_retrieval.py))
  - BM25 (`BM25Okapi`, `k1=1.5`, `b=0.75`) via `rank_bm25` ([bm25_retrieval.py](bm25_retrieval.py))
- **Fusion:** `reciprocal_rank_fusion(rankings, k=60)` with 1-based ranks and deterministic `(-score, doc_id)` tie-breaking ([rrf.py](rrf.py)).
- **Metrics:** Average Precision (AP), Mean Average Precision (MAP), `P@3`, and `R@3` ([metrics.py](metrics.py)).

## Results

Measured with `python3 evaluate.py` (`k=60`, cutoff `3`):

### Per-query Average Precision

| Query | TF-IDF | BM25 | RRF (k=60) | Text |
| --- | ---: | ---: | ---: | --- |
| Q1 | 0.8875 | 0.8875 | 0.8875 | wooden toys for children |
| Q2 | 1.0000 | 1.0000 | 1.0000 | traditional cotton saree |
| Q3 | 0.9167 | 0.9167 | 0.9167 | clay pot for drinking water |
| Q4 | 0.6250 | 0.6000 | 0.6000 | handmade wooden toys |
| Q5 | 0.6389 | 0.6389 | 0.6389 | saree for women |

### Overall Metrics

| Method | MAP | P@3 | R@3 |
| --- | ---: | ---: | ---: |
| TF-IDF | 0.8136 | 0.6000 | 0.6167 |
| BM25 | 0.8086 | 0.6000 | 0.6167 |
| RRF | 0.8086 | 0.6000 | 0.6167 |

Sweeping the RRF rank constant across `k ∈ {1, 10, 30, 60, 100}` yields `MAP = 0.8086` for every value.

### Observations / failure cases

- **No diversity gain yet:** TF-IDF and BM25 are both exact-match lexical rankers and produce nearly identical rankings on this 15-document corpus, so RRF does not outperform either individual ranker (and is invariant to `k`).
- **Morphology mismatch:** Neither ranker stems or lemmatizes tokens, so `"toys"` in `Q1` and `Q4` does not match `"toy"` in `D1`, `D2`, `D3`, and `D13`.

This is a small-scale reproduction, not a claim to have replicated the original TREC or LETOR results.

## Research Findings (V5 — 45 Real BEIR Settings)

**"When Should Retrievers Have Equal Voting Power? A Study of Peak-Normalized Reciprocal Rank Fusion Under Limited Supervision"**

Full V4 & V5 writeups, plots, unit tests, deduplicated `RRF-CC` (`155` configs), `P@1` disagreement diagnostics, cumulative relevance crossover meta-analysis, and 7-estimator reliability sweep are in [experiments/FINDINGS.md](experiments/FINDINGS.md) and reproduced by [experiments/v5_validation.py](experiments/v5_validation.py).

- **V5 bug fixes (`4/4` unit tests pass):** `Z-Score CombSUM` zero-weight endpoint skip, rounded equal-`k` tie-breaking (`PN([k,k]) == Std RRF(k)`), linear-gain `nDCG@10` matching `pytrec_eval`, and deduplicated `RRF-CC` (`155` unique configs strictly containing all `25` `PN-AC-RRF` configs).
- **45-setting meta-analysis (`SciFact`, `NFCorpus`, `ArguAna` × `15` pairs):**
  - Low-supervision (`n=10`): `PN-AC-RRF` beats `Tuned RRF (k)` on **`28/45`** settings (mean `+0.0020`), but beats deduplicated `RRF-CC (155)` on only **`10/45`** (mean `-0.0077`) — confirming gains are **conditional on balanced/shallow-crossover pairs**, not universal.
  - On SciFact, the **only 2 crossover pairs** (`bm25+tfidf_char`, `bm25_short+tfidf_char`) were the **only 2/15 pairs where `PN` beat `RRF-CC (155)`**; on NFCorpus, late crossovers (`d=50–100`) on asymmetric pairs did not rescue `PN`.
  - **Reliability-Weighted PN (`β=1.0`, train-estimated `q_r`):** **`P@3`** (`+0.0045` mean, `35/45` wins, worst `-0.0036`) and **`nDCG@10`** (`+0.0043` mean, `36/45` wins, worst `-0.0039`) strongly beat `P@1` (`22/45` wins, broken by ArguAna's `0.00%` rank-1 self-retrieval artifact).

## Reproduction instructions

```bash
cd retrieval/reciprocal-rank-fusion
python3 evaluate.py
```

Individual rankers and RRF can also be run directly:

```bash
python3 tfidf_retrieval.py
python3 bm25_retrieval.py
python3 rrf.py
```
