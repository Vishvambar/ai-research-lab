# When Should Retrievers Have Equal Voting Power? A Study of Peak-Normalized Reciprocal Rank Fusion Under Limited Supervision

> **V4 Revision Log (addressing every item in peer review):**
> - **Reference-compatible metric:** Switched `ndcg_at_k` default to **linear gain** (`gain = rel`), matching `pytrec_eval` / BEIR `ndcg_cut` (verified unit test: `nDCG@1 = 0.5000`; NFCorpus `BM25 nDCG@10 = 0.30621`, exact match to 5 decimals; exponential gain retained as `gain="exp"` sensitivity check).
> - **Official disjoint BEIR partitions:** SciFact uses official `train → test` (`807` eligible after excluding `2` exact overlaps → `300` test). NFCorpus uses official `dev → test` (`323` eligible after excluding `1` exact overlap → `323` test).
> - **Complete baselines & expanded `RRF-CC`:** Added `Best Single (train)`, emphasized 1-parameter **`Tuned RRF (k)`**, added `α ∈ {0, 1}` endpoints to all weight grids, and **expanded `RRF-CC` (`200` configs)** to strictly contain all `25` `PN-AC-RRF` configurations plus `α ∈ {0, 1}`.
> - **Exact random tie-breaking & tie-count reporting:** Evaluated exact expectation over all tied-optimal training configs and logged mean tie counts at `n = 5, 10`.
> - **Randomized simulator doc IDs:** Eliminated `doc_ids[:n_rel]` lexicographic tie-breaking bias in `bench_data.py`.
> - **Top-rank diagnostics & overlap metrics:** Added `Precision@1`, conditional rank-1 disagreement counts, `Jaccard@10`, `RBO(p=0.9)`, per-query `nDCG@10` correlation, and oracle pair gain.
> - **Strict statistical wording:** Removed equivalence claims from non-significant p-values, and kept low-supervision (`n = 5, 10`) subsamples clearly distinct from full-tuning-set query-level bootstrap inference.
> - **Exploratory extension:** Tested reliability-weighted PN-AC-RRF (`q_r^β · (k_r+1)/(k_r+r)` with `q_r = P@1` estimated on train only).

---

## 1. Formulation, Prior Art, and Half-Maximum Rank Interpretation

Peak-Normalized Asymmetric-Curvature RRF (**PN-AC-RRF**) is a **constrained 2-parameter subfamily** of Generalized Weighted RRF / RRF-CC (Bruch, Gai, and Ingber, *TOIS* 2023):

$$\text{RRF-CC}(d) = \frac{\alpha}{k_1 + r_1(d)} + \frac{1 - \alpha}{k_2 + r_2(d)} \qquad\text{(3 parameters)}$$

Fixing $\alpha = \frac{k_1 + 1}{k_1 + k_2 + 2}$ yields:

$$\text{PN-AC-RRF}(d) = \sum_{r=1}^{M} \frac{k_r + 1}{k_r + r_r(d)} = \sum_{r=1}^{M} \frac{1}{1 + \frac{r_r(d) - 1}{k_r + 1}} \qquad\text{(2 parameters)}$$

- **Equal peak contribution:** $f(k, 1) = 1.0$ for every retriever.
- **Monotonic decay & independent tail control:** $\partial f / \partial r = -(k+1)/(k+r)^2 < 0$, while $\partial f / \partial k = (r-1)/(k+r)^2 > 0$ for all $r > 1$ (and $0$ at $r = 1$).
- **Half-maximum rank:** Setting $f(k, r) = \frac{1}{2}$ gives $r_{1/2} = k + 2$ (`k=1 → rank 3`, `k=5 → 7`, `k=10 → 12`, `k=20 → 22`, `k=60 → 62`).

Because larger $k$ also increases cumulative mass after rank 1 ($V(k, 20) = 5.29$ at $k=1$ vs. $11.73$ at $k=10$), we compare directly against **Mass-Normalized AC-RRF (MV-AC-RRF)**, where each retriever distributes exactly $1.0$ total mass across its top-$C$ ranks.

---

## 2. Official-Split BEIR Results (`pytrec_eval`-Compatible Linear `nDCG@10`)

![V4 Official-Split Sample Efficiency](results/v4_official_splits.png)

### A. Standalone Test Performance & Top-Rank Disagreement Diagnostics

| Dataset | `BM25` nDCG@10 / P@1 | `Char-TFIDF` nDCG@10 / P@1 | `LSA` nDCG@10 / P@1 |
| --- | :---: | :---: | :---: |
| **SciFact** (`300` test) | `0.65228` / `52.33%` | `0.63369` / `48.00%` | `0.37794` / `24.33%` |
| **NFCorpus** (`323` test) | `0.30621` / `42.72%` | `0.30647` / `40.87%` | `0.24232` / `30.34%` |

| Pair | `R1`-only P@1 | `R2`-only P@1 | Ratio | `Jaccard@10` | `RBO(0.9)` | Eff. corr (`nDCG@10`) | Oracle gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SciFact `BM25+Char`** | 34 | 21 | **1.62 : 1** | 0.370 | 0.521 | 0.747 | `+0.0709` |
| **NFCorpus `BM25+Char`** | 28 | 22 | **1.27 : 1** | 0.339 | 0.445 | 0.878 | `+0.0433` |
| **SciFact `BM25+LSA`** | 101 | 17 | **5.94 : 1** | 0.209 | 0.311 | 0.467 | `+0.0405` |
| **NFCorpus `BM25+LSA`** | 64 | 24 | **2.67 : 1** | 0.300 | 0.390 | 0.728 | `+0.0366` |

### B. SciFact `BM25 + Char-TFIDF` (`train 807 → test 300`, 200 reps/budget, linear `nDCG@10`)

| Method | `#cfg` | `n=5` | `n=10` | `n=25` | `n=50` | `n=100` | `all (807)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Best Single (train) | 2 | 0.6446 | 0.6455 | 0.6487 | 0.6480 | 0.6503 | 0.6523 |
| Std RRF (`k=60`) | 1 | 0.6524 | 0.6524 | 0.6524 | 0.6524 | 0.6524 | 0.6524 |
| **Tuned RRF (`k`, 1p)** | 5 | **0.6621** | **0.6635** | 0.6646 | 0.6660 | 0.6666 | 0.6675 |
| WRRF `k=60` (`α`) | 11 | 0.6497 | 0.6502 | 0.6524 | 0.6523 | 0.6534 | 0.6523 |
| Joint WRRF (`α, k`) | 55 | 0.6536 | 0.6557 | 0.6604 | 0.6622 | 0.6640 | 0.6659 |
| Unnorm AC-RRF | 25 | 0.6543 | 0.6567 | 0.6612 | 0.6622 | 0.6649 | 0.6675 |
| Mass-Norm AC-RRF | 25 | 0.6560 | 0.6581 | 0.6638 | 0.6651 | 0.6693 | 0.6760 |
| **PN-AC-RRF (2p)** | 25 | 0.6611 | 0.6631 | **0.6674** | **0.6688** | **0.6699** | **0.6795** |
| RRF-CC (expanded, 3p) | 200 | 0.6542 | 0.6585 | 0.6637 | 0.6660 | 0.6682 | 0.6779 |
| Z-Score *(raw scores)* | 11 | 0.6669 | 0.6707 | 0.6771 | 0.6804 | 0.6844 | 0.6876 |

*Mean tied-optimal configs at `(n=5, n=10)`: `Tuned RRF = (2.8, 1.8)`, `PN-AC-RRF = (6.9, 2.7)`, `RRF-CC (exp.) = (52.2, 15.2)`.*

Full-tune query-level paired bootstrap (`PN-AC-RRF` minus baseline, 10k resamples, Holm-Bonferroni):
- vs `Best Single (train)`: **`+0.0272`** (`95% CI [+0.0147, +0.0404]`, `p_holm = 0.0012`)
- vs `Std RRF (k=60)`: **`+0.0271`** (`95% CI [+0.0093, +0.0452]`, `p_holm = 0.0110`)
- vs `Tuned RRF (k)`: `+0.0120` (`95% CI [-0.0017, +0.0259]`, `p_holm = 0.2526`)
- vs `Joint WRRF (α,k)`: `+0.0135` (`95% CI [+0.0030, +0.0246]`, `p_holm = 0.0528`)
- vs `Mass-Norm AC-RRF`: `+0.0034` (`95% CI [-0.0033, +0.0104]`, `p_holm = 0.6819`)
- vs `RRF-CC (exp.)`: `+0.0016` (`95% CI [-0.0049, +0.0083]`, `p_holm = 0.6819`)

### C. NFCorpus `BM25 + Char-TFIDF` (`dev 323 → test 323`, 200 reps/budget, linear `nDCG@10`)

| Method | `#cfg` | `n=5` | `n=10` | `n=25` | `n=50` | `n=100` | `all (323)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Best Single (train) | 2 | 0.3064 | 0.3064 | 0.3064 | 0.3065 | 0.3065 | 0.3065 |
| Std RRF (`k=60`) | 1 | 0.3135 | 0.3135 | 0.3135 | 0.3135 | 0.3135 | 0.3135 |
| **Tuned RRF (`k`, 1p)** | 5 | **0.3183** | **0.3189** | **0.3193** | **0.3195** | **0.3196** | **0.3196** |
| Joint WRRF (`α, k`) | 55 | 0.3121 | 0.3130 | 0.3134 | 0.3135 | 0.3139 | 0.3145 |
| Unnorm AC-RRF | 25 | 0.3119 | 0.3124 | 0.3125 | 0.3129 | 0.3129 | 0.3083 |
| Mass-Norm AC-RRF | 25 | 0.3134 | 0.3133 | 0.3140 | 0.3137 | 0.3131 | 0.3109 |
| **PN-AC-RRF (2p)** | 25 | 0.3174 | 0.3179 | 0.3184 | 0.3189 | 0.3190 | 0.3187 |
| RRF-CC (expanded, 3p) | 200 | 0.3128 | 0.3136 | 0.3140 | 0.3144 | 0.3141 | 0.3087 |
| Z-Score *(raw scores)* | 11 | 0.3147 | 0.3158 | 0.3178 | 0.3193 | 0.3198 | 0.3222 |

*Mean tied-optimal configs at `(n=5, n=10)`: `Tuned RRF = (1.7, 1.2)`, `PN-AC-RRF = (2.1, 1.1)`, `RRF-CC (exp.) = (13.6, 4.5)`.*

Full-tune query-level paired bootstrap: none of the differences vs `PN-AC-RRF` reach statistical significance after Holm-Bonferroni correction (e.g., vs `Tuned RRF`: `-0.0009`, `p_holm = 0.6615`; vs `RRF-CC (exp.)`: `+0.0101`, `95% CI [+0.0014, +0.0193]`, `p_holm = 0.1090`).

### D. Asymmetric `BM25 + LSA` Failure Cases (full tuning budget)

| Dataset | Best Single | `Std RRF(60)` | `Tuned RRF(k)` | `Joint WRRF` | `Mass-Norm` | `PN-AC-RRF` | `RRF-CC (exp.)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SciFact `BM25+LSA`** (`5.94:1` P@1 ratio) | 0.6523 | 0.5339 | 0.6038 | 0.6526 | **0.6532** | 0.6240 | **0.6532** |
| **NFCorpus `BM25+LSA`** (`2.67:1` P@1 ratio) | 0.3062 | 0.2710 | 0.2947 | 0.3062 | **0.3116** | 0.2947 | 0.3102 |

Query-level paired bootstrap (`PN-AC-RRF` minus baseline):
- **SciFact:** vs `Best Single`: **`-0.0283`** (`p_holm = 0.0060`); vs `Mass-Norm` & `RRF-CC (exp.)`: **`-0.0292`** (`p_holm = 0.0050`).
- **NFCorpus:** vs `Mass-Norm`: **`-0.0169`** (`p_holm = 0.0020`); vs `RRF-CC (exp.)`: **`-0.0155`** (`p_holm = 0.0168`).

---

## 3. Controlled Simulator (Randomized Relevant Doc IDs)

Re-running the specialist+generalist simulator with **randomized `rel_idx`** per query confirms zero lexicographic tie bias (`n=300` train, `n=300` held-out test, MAP):

| Method | `n=5` | `n=10` | `n=25` | `n=100` | `all (300)` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Std RRF (`k=60`) | 0.4938 | 0.4938 | 0.4938 | 0.4938 | 0.4938 |
| Tuned RRF (`k`) | 0.5243 | 0.5265 | 0.5290 | 0.5317 | 0.5337 |
| Joint WRRF (`α, k`) | 0.5144 | 0.5204 | 0.5263 | 0.5307 | 0.5337 |
| Mass-Norm AC-RRF | 0.5152 | 0.5225 | 0.5277 | 0.5317 | 0.5338 |
| **PN-AC-RRF (2p)** | **0.5343** | **0.5375** | **0.5466** | 0.5508 | 0.5525 |
| RRF-CC (exp., 3p) | 0.5306 | 0.5366 | 0.5456 | **0.5517** | **0.5532** |

Full-tune query-level paired bootstrap (`n=300` held-out queries): `PN-AC-RRF` beats `Tuned RRF (k)`, `Joint WRRF`, and `Mass-Norm AC-RRF` by **`+0.0187` to `+0.0189 MAP`** (`95% CI [+0.0126, +0.0252]`, `p_holm = 0.0010`), while showing no statistically detectable gap from expanded `RRF-CC` (`-0.0007`, `p_holm = 0.4652`).

---

## 4. Exploratory Extension: Reliability-Weighted PN-AC-RRF

Scaling each retriever's rank-1 contribution by $q_r^\beta$ (where $q_r$ is its standalone `P@1` estimated on the **tuning split only**):

$$S(d) = \sum_r q_r^\beta \cdot \frac{k_r + 1}{k_r + r_r(d)}$$

| Pair (train `P@1`: `q1, q2`) | `β = 0.0` (PN) | `β = 0.5` | `β = 1.0` | `β = 2.0` |
| --- | ---: | ---: | ---: | ---: |
| **SciFact `BM25+Char`** (`0.540, 0.483`) | **0.6795** | 0.6761 | 0.6788 | 0.6778 |
| **NFCorpus `BM25+Char`** (`0.396, 0.406`) | 0.3187 | 0.3186 | 0.3185 | **0.3196** |
| **SciFact `BM25+LSA`** (`0.540, 0.237`) | 0.6240 | 0.6386 | 0.6470 | **0.6518** |
| **NFCorpus `BM25+LSA`** (`0.396, 0.251`) | 0.2947 | 0.3037 | 0.3054 | **0.3063** |

*Exploratory observation:* Scaling peak voting power by train-estimated `P@1` preserves balanced-pair performance while recovering almost all of PN-AC-RRF's loss on the asymmetric `BM25+LSA` pairs (`0.6240 → 0.6518` on SciFact; `0.2947 → 0.3063` on NFCorpus).

---

## 5. Honest Summary of Supported vs. Unsupported Hypotheses

| Hypothesis | Status in V4 |
| --- | --- |
| PN-AC-RRF improves over fixed `Std RRF (k=60)` on balanced pairs | **Supported** on SciFact (`+0.0271`, `p_holm=0.0110`) & simulator (`+0.0587`, `p_holm=0.0010`); positive but non-significant on NFCorpus (`+0.0053`, `p_holm=0.4320`). |
| PN-AC-RRF outperforms 3-param `RRF-CC` under low supervision (`n=5–10`) | **Supported numerically** in all 3 balanced comparisons (`+0.0069` / `+0.0046` SciFact, `+0.0046` / `+0.0043` NFCorpus, `+0.0037` / `+0.0009` simulator), with far fewer tied-optimal configs (`6.9` vs `52.2` at `n=5` on SciFact). |
| PN-AC-RRF consistently beats 1-param **`Tuned RRF (k)`** under low supervision | **Unsupported** — `Tuned RRF (k)` edges out `PN-AC-RRF` at `n=5` and `n=10` on both SciFact and NFCorpus `BM25+Char` (small differences). |
| Equal rank-1 parity fails under large top-rank reliability asymmetry | **Supported** — significant losses on both SciFact (`5.94:1` P@1 disagreement, `-0.0292`, `p_holm=0.0050`) and NFCorpus (`2.67:1`, `-0.0169`, `p_holm=0.0020`). |
| Formal statistical equivalence with `RRF-CC` | **Not claimed** — non-significant p-values do not establish equivalence without a predefined non-inferiority margin. |

## 6. V5 Scale-Up: 45 Real BEIR Settings (`SciFact`, `NFCorpus`, `ArguAna`)

Executed via [v5_validation.py](v5_validation.py) with a vectorized NumPy engine (mathematically identical to `fusion_methods.py`).

### Bug Fixes Verified by Unit Tests (`4/4 PASS`)
1. **`Z-Score CombSUM` zero-weight endpoint fix:** Skips retrievers with `w == 0` so excluded retrievers cannot inject zero-scored docs above negative z-scores.
2. **Equal-`k` ranking equivalence:** `_sort_scores` rounds scores to `12` decimals before `doc_id` tie-breaking; verified `PN-AC-RRF([k, k]) == Std RRF(k)` across all `k ∈ {1, 5, 10, 20, 60}` and on real BEIR queries.
3. **Deduplicated `RRF-CC` grid:** Reduced from `200` to **`155` unique configurations** (canonicalizing unused `k_r` when `α ∈ {0, 1}` and removing duplicate `PN` entries), strictly containing all `25` `PN-AC-RRF` configs.
4. **Reference-compatible linear `nDCG@10`:** Confirmed `nDCG@1 = 0.5000` (linear) vs `0.3333` (exp).

### Meta-Analysis Across 45 Settings (`6` retrievers × `15` pairs × `3` datasets)

*(Descriptive statistics — the 45 settings share datasets and retrievers.)*

![V5 Meta-Analysis Across 45 Settings](results/v5_meta_analysis.png)

| Per-Dataset Summary | Full `PN − RRF-CC (155)` | Full `PN − Tuned RRF(k)` | `n=10` `PN − RRF-CC (155)` |
| --- | ---: | ---: | ---: |
| **SciFact** (`15` pairs) | `-0.0107` | `+0.0131` | `-0.0087` |
| **NFCorpus** (`15` pairs) | `-0.0059` | `+0.0001` | `-0.0019` |
| **ArguAna** (`15` pairs) | `-0.0148` | `+0.0048` | `-0.0125` |

- **Overall low-supervision (`n = 10`):**
  - `PN-AC-RRF` vs `Tuned RRF (k)`: mean **`+0.0020`**, wins **`28/45`** settings.
  - `PN-AC-RRF` vs deduplicated `RRF-CC (155)`: mean **`-0.0077`**, wins **`10/45`** settings — confirming that `PN-AC-RRF`'s low-supervision win is **conditional on balanced/early-crossover pairs**, not universal across arbitrary pairs.
- **Cumulative Relevance Crossover Hypothesis (`11` crossover vs `34` non-crossover pairs):**
  - Mean `PN − RRF-CC`: crossover **`-0.0058`** vs non-crossover **`-0.0119`**.
  - On **SciFact**, the **only 2 crossover pairs** (`bm25+tfidf_char`, `bm25_short+tfidf_char`) were the **only 2/15 pairs where `PN` beat `RRF-CC (155)`** (`+0.0015` and `+0.0057` full; `+0.0031` and `+0.0036` at `n=10`).
  - On **ArguAna**, the **only crossover pair** (`tfidf_word+tfidf_char`) tied `RRF-CC (155)` full (`0.3985`) and beat it at `n=10` (`+0.0013`).
  - On **NFCorpus**, **late crossovers** (`d = 50–100`) on asymmetric pairs (`bm25+lsa_semantic`, `str=0.238`, `ΔP@1=0.146`) did **not** save `PN` (`-0.0155`), causing the pooled Spearman correlation between crossover strength and `PN − TunedK` to be negative (`ρ = -0.351`, `p = 0.0180`).
- **Spearman correlations across 45 settings:** `|ΔP@1|(tune)` vs `PN − RRF-CC`: `ρ = -0.129`; `|ΔP@1|(tune)` vs `PN − TunedK`: `ρ = +0.197`; `oracle_gain(tune)` vs `PN − Std60`: `ρ = +0.173`.

### Reliability-Estimator Comparison (`q_r`, `β = 1.0`, estimated on tune split only)

| Estimator | Mean `nDCG@10` | Mean `Δ` vs Plain `PN` | Worst `Δ` | Wins / 45 |
| --- | ---: | ---: | ---: | ---: |
| `p1` | 0.4296 | `+0.0033` | `-0.0045` | 22/45 |
| `smooth_p1` | 0.4295 | `+0.0033` | `-0.0045` | 22/45 |
| **`p3`** | **0.4308** | **`+0.0045`** | **`-0.0036`** | **35/45** |
| `p5` | 0.4298 | `+0.0036` | `-0.0187` | 35/45 |
| `mrr` | 0.4303 | `+0.0041` | `-0.0171` | 36/45 |
| **`ndcg10`** | **0.4305** | **`+0.0043`** | **`-0.0039`** | **36/45** |
| `auc_g` | 0.4297 | `+0.0035` | `-0.0040` | 34/45 |

**ArguAna rank-1 artifact:** Because ArguAna queries appear in the corpus at rank 1 with relevance `0`, every retriever has `test P@1 = 0.00%` — explaining why `p1`/`smooth_p1` only won `22/45` settings. **`P@3` and `nDCG@10`** are the strongest, safest reliability estimators (`+0.0045` / `+0.0043`, `35–36/45` wins, worst regression only `-0.0036` / `-0.0039`).

## 7. Next Milestones

- **Neural retrieval validation:** Evaluate `BM25` + `MiniLM`, `BGE-small`, and `E5-small` on `SciFact`, `NFCorpus`, `FiQA`, `ArguAna`, and `TREC-COVID` (requires a GPU/PyTorch environment; this CPU-only machine has no `torch`/`sentence-transformers`).
- **Pre-registered equivalence/non-inferiority testing** with shallow-depth crossover metrics ($d \le 10$) rather than full-depth crossover.

## Reproducibility

```bash
cd retrieval/reciprocal-rank-fusion/experiments
python3 v5_validation.py         # 45 real BEIR settings (SciFact, NFCorpus, ArguAna), 4/4 unit tests, reliability sweep
python3 v4_validation.py         # Detailed sample-efficiency curves (200 reps/budget) & P@1 disagreements
```
