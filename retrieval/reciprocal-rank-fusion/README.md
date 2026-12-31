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

## Research Findings (BEIR-Validated Study)

A peer-review-driven experimental study across **real BEIR datasets** (`SciFact`, `NFCorpus`) and controlled benchmarks is in [experiments/](experiments/). See [experiments/FINDINGS.md](experiments/FINDINGS.md) for the full writeup, statistical audit (10k paired bootstrap + Holm-Bonferroni), plots, and negative results.

**Main finding — When Equalizing Rank-1 Contributions Helps vs. Fails (graded NFCorpus `nDCG@10`, non-overlapping 5-fold OOF query-level bootstrap):**
`PN-AC-RRF` (`(k_r + 1) / (k_r + r)`) is a 2-parameter constrained subfamily of 3-parameter `RRF-CC` (Bruch et al., TOIS 2023):
- **Specialist+generalist simulator (`n=600` unique queries):** `PN-AC-RRF` (`0.5492`) beats `Joint WRRF`, `Unnorm AC-RRF`, and `Mass-Norm AC-RRF` (`+0.0188` to `+0.0190 MAP`, `p_holm = 0.0012`), close to 3-param `RRF-CC` (`0.5515`).
- **Balanced real BEIR (`BM25 + Char-TFIDF`):** Beats `Std RRF(k=60)` (`+0.0224`, `p_holm = 0.0290`) and `WRRF(k=60)` (`+0.0184`, `p_holm = 0.0096`) on SciFact, and matches `Mass-Norm` and `RRF-CC` at query level (no significant gap over `Mass-Norm`/`RRF-CC` on SciFact or NFCorpus).
- **Strongly asymmetric real BEIR (`BM25 + LSA`):** Significantly **worse** than `Unnorm AC-RRF`, `Mass-Norm`, and `RRF-CC` on both SciFact (`-0.0267` to `-0.0292`, `p_holm = 0.0050`) and NFCorpus (`-0.0192` to `-0.0196`, `p_holm = 0.0024`) because equal rank-1 parity cannot suppress weak top-1 errors.
- **Weak-Orthogonal Trap in Decorrelation-RRF:** Matched `Decorr-RRF(k)` boosts equal-strength synthetic ensembles (`+0.0261 MAP`, `p_holm = 0.0008`), but hurts real BEIR at `k=60` (`-0.0230` SciFact `p_holm=0.0064`, `-0.0106` NFCorpus `p_holm=0.0056`) because the most orthogonal retriever (`LSA`) is also the weakest.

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
