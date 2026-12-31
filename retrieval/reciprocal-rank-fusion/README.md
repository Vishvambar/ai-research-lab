# Reciprocal Rank Fusion (RRF)

**Status:** Small-scale implementation and baseline measurements complete.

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

## Research Findings (V4 — Official-Split BEIR Study)

**"When Should Retrievers Have Equal Voting Power? A Study of Peak-Normalized Reciprocal Rank Fusion Under Limited Supervision"**

Full V4 writeup, plots, expanded `RRF-CC` comparisons, `P@1` disagreement diagnostics, and exploratory reliability-scaled PN-AC-RRF are in [experiments/FINDINGS.md](experiments/FINDINGS.md) and reproduced by [experiments/v4_validation.py](experiments/v4_validation.py).

- **Reference-compatible evaluation:** Linear-gain `nDCG@10` matching `pytrec_eval` (NFCorpus `BM25 = 0.30621`), official disjoint BEIR splits (`SciFact train 807 → test 300`; `NFCorpus dev 323 → test 323` with exact text overlaps removed), randomized simulator doc IDs, and exact random tie-breaking expectation.
- **Key honest takeaways:**
  - `PN-AC-RRF` (`(k_r + 1)/(k_r + r)`) is a 2-parameter constrained subfamily of 3-parameter `RRF-CC` (Bruch et al., TOIS 2023) with half-maximum rank `r_{1/2} = k + 2`.
  - On balanced real BEIR pairs (`BM25 + Char-TFIDF`), `PN-AC-RRF` numerically outperforms expanded 3-param `RRF-CC` at `n = 5–10` with far fewer tied-optimal configs (`6.9` vs `52.2` on SciFact `n=5`), while 1-param **`Tuned RRF (k)`** slightly edges it out at `n = 5–10` on both datasets.
  - Under large `P@1` disagreement (`BM25 + LSA`: `5.94:1` SciFact, `2.67:1` NFCorpus), `PN-AC-RRF` significantly degrades below `Mass-Norm AC-RRF` and `RRF-CC` (`-0.0292` and `-0.0169`, `p_holm ≤ 0.0050`).
  - Exploratory **reliability-scaled PN-AC-RRF** (`q_r^β` using train-estimated `P@1`) recovers nearly all of that asymmetric loss (`0.6240 → 0.6518` SciFact; `0.2947 → 0.3063` NFCorpus) while preserving balanced-pair performance.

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
