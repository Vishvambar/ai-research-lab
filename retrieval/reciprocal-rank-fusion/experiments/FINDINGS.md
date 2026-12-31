# Does Equalizing Top-Rank Contributions Improve Rank Fusion Under Limited Supervision?

> **Revision log:**
> - **v3 (current):** Fixed two code-review issues:
>   1. **Graded relevance on NFCorpus:** Preserved integer relevance grades (`{1: 11758, 2: 576}`) in `beir_loader.py` and updated `ndcg_at_k` to standard TREC/BEIR graded DCG (`(2^rel - 1) / log2(rank + 1)`).
>   2. **Query-level statistical testing:** Replaced the invalid bootstrap over 20 overlapping split means with **non-overlapping 5-fold out-of-fold (OOF) query-level paired bootstrap** (10,000 resamples, Phipson-Smyth `+1` floor, Holm-Bonferroni correction), so every query is evaluated as held-out **exactly once**. The 20-split curves are retained purely as descriptive split-variation summaries.
> - **v2:** Added real public BEIR benchmarks (SciFact, NFCorpus), 3-parameter `RRF-CC` (Bruch et al., TOIS 2023), `Mass-Norm AC-RRF`, matched `Decorr-RRF(k)` ablation, and relabeled the 400-doc corpus as synthetic.

---

## 1. Position Within Existing Literature

Peak-Normalized Asymmetric-Curvature RRF (PN-AC-RRF) is a **constrained 2-parameter subfamily** of Generalized Weighted RRF / RRF-CC (Bruch, Gai, and Ingber, *TOIS* 2023):

$$\text{RRF-CC}(d) = \frac{\alpha}{k_1 + r_1(d)} + \frac{1 - \alpha}{k_2 + r_2(d)} \qquad\text{(3 parameters)}$$

Setting $w_r = k_r + 1$ — equivalently, for two retrievers, fixing the mixing weight to $\alpha = \frac{k_1 + 1}{k_1 + k_2 + 2}$ — yields:

$$\text{PN-AC-RRF}(d) = \sum_{r} \frac{k_r + 1}{k_r + \text{rank}_r(d)} \qquad\text{(2 parameters)}$$

Thus, $\text{PN-AC-RRF} \subseteq \text{Generalized WRRF / RRF-CC}$. Its candidate contribution is a specific **inductive bias**: enforcing equal rank-1 voting power across retrievers while allowing independent tail-decay rates $k_r$.

### Voting-Mass Observation

While $f(k, 1) = 1.0$, its derivative with respect to $k$ is:

$$\frac{\partial}{\partial k}\left(\frac{k+1}{k+r}\right) = \frac{r - 1}{(k + r)^2} > 0 \quad \forall\, r > 1$$

| $k$ | Rank-1 contribution | Cumulative mass $V(k, 20)$ |
| ---: | ---: | ---: |
| 1 | 1.000 | 5.29 |
| 5 | 1.000 | 9.20 |
| 10 | 1.000 | 11.73 |
| 20 | 1.000 | 14.30 |
| 60 | 1.000 | 17.42 |

To isolate **rank-1 parity** from **total voting mass**, we compare against **Mass-Normalized AC-RRF (MV-AC-RRF)**, where each retriever distributes exactly $1.0$ total mass across its top-$C$ ranks.

---

## 2. Main Results (Graded NFCorpus nDCG@10 & Non-Overlapping 5-Fold OOF Testing)

![Sample Efficiency Across Benchmarks](results/reviewer_sample_efficiency.png)

### A. Non-Overlapping 5-Fold OOF Query-Level Results (every query held out once)

| Benchmark & Pair | Singles (`R1 / R2`) | Std RRF (`k=60`) | Joint WRRF (`α, k`) | Mass-Norm AC-RRF | **PN-AC-RRF** (2p) | RRF-CC (3p) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| **Simulator `Spec+Gen`** *(MAP, n=600)* | `0.3641 / 0.4193` | 0.4977 | 0.5303 | 0.5302 | **0.5492** | 0.5515 |
| **SciFact `BM25+Char`** *(nDCG@10, n=300)* | `0.6523 / 0.6337` | 0.6524 | 0.6602 | 0.6760 | **0.6748** | 0.6752 |
| **NFCorpus `BM25+Char`** *(graded nDCG@10, n=323)* | `0.3071 / 0.3068` | 0.3141 | 0.3173 | 0.3173 | **0.3170** | 0.3136 |
| **SciFact `BM25+LSA`** *(nDCG@10, n=300)* | `0.6523 / 0.3779` | 0.5338 | 0.6524 | **0.6532** | 0.6240 | 0.6507 |
| **NFCorpus `BM25+LSA`** *(graded nDCG@10, n=323)* | `0.3071 / 0.2425` | 0.2716 | 0.3029 | **0.3125** | 0.2929 | 0.3122 |

### B. Query-Level Paired Bootstrap (`PN-AC-RRF` minus baseline, 10k resamples, Holm-Bonferroni)

- **Simulator `Spec+Gen` (`n = 600` unique queries, MAP):**
  - vs Std RRF(`k=60`): **`+0.0515`** (`95% CI [+0.0414, +0.0616]`, `p_holm = 0.0012`)
  - vs WRRF(`k=60, α`): **`+0.0453`** (`95% CI [+0.0355, +0.0552]`, `p_holm = 0.0012`)
  - vs Joint WRRF(`α,k`): **`+0.0188`** (`95% CI [+0.0140, +0.0236]`, `p_holm = 0.0012`)
  - vs Unnorm AC-RRF: **`+0.0188`** (`95% CI [+0.0140, +0.0236]`, `p_holm = 0.0012`)
  - vs Mass-Norm AC-RRF: **`+0.0190`** (`95% CI [+0.0142, +0.0238]`, `p_holm = 0.0012`)
  - vs 3-param RRF-CC: `-0.0023` (`95% CI [-0.0045, -0.0001]`, `p_holm = 0.0400`)
- **SciFact `BM25+Char` (`n = 300` unique queries, binary nDCG@10):**
  - vs Std RRF(`k=60`): **`+0.0224`** (`95% CI [+0.0061, +0.0389]`, `p_holm = 0.0290`)
  - vs WRRF(`k=60, α`): **`+0.0184`** (`95% CI [+0.0069, +0.0303]`, `p_holm = 0.0096`)
  - vs Joint WRRF(`α,k`): `+0.0146` (`95% CI [+0.0030, +0.0264]`, `p_raw = 0.0132`, `p_holm = 0.0528`)
  - vs Unnorm AC-RRF: `+0.0127` (`95% CI [+0.0004, +0.0252]`, `p_raw = 0.0404`, `p_holm = 0.1212`)
  - vs Mass-Norm AC-RRF: `-0.0013` (`95% CI [-0.0104, +0.0078]`, `p_holm = 1.0000`)
  - vs 3-param RRF-CC: `-0.0004` (`95% CI [-0.0047, +0.0037]`, `p_holm = 1.0000`)
- **NFCorpus `BM25+Char` (`n = 323` unique queries, graded nDCG@10):**
  - All pairwise differences vs baselines are statistically indistinguishable at query level (`p_holm = 1.0000`; `Δ` vs `RRF-CC` = `+0.0034`, `95% CI [-0.0013, +0.0082]`, `p_raw = 0.1670`).
- **SciFact `BM25+LSA` (`n = 300` unique queries, asymmetric strength `0.6523` vs `0.3779`):**
  - vs Joint WRRF(`α,k`): **`-0.0284`** (`95% CI [-0.0466, -0.0112]`, `p_holm = 0.0050`) — **fails**
  - vs Unnorm AC-RRF: **`-0.0288`** (`95% CI [-0.0469, -0.0115]`, `p_holm = 0.0050`) — **fails**
  - vs Mass-Norm AC-RRF: **`-0.0292`** (`95% CI [-0.0466, -0.0128]`, `p_holm = 0.0050`) — **fails**
  - vs 3-param RRF-CC: **`-0.0267`** (`95% CI [-0.0444, -0.0099]`, `p_holm = 0.0050`) — **fails**
- **NFCorpus `BM25+LSA` (`n = 323` unique queries, graded nDCG@10, asymmetric `0.3071` vs `0.2425`):**
  - vs Unnorm AC-RRF: **`-0.0192`** (`95% CI [-0.0304, -0.0086]`, `p_holm = 0.0024`) — **fails**
  - vs Mass-Norm AC-RRF: **`-0.0196`** (`95% CI [-0.0308, -0.0088]`, `p_holm = 0.0024`) — **fails**
  - vs 3-param RRF-CC: **`-0.0192`** (`95% CI [-0.0304, -0.0086]`, `p_holm = 0.0024`) — **fails**

### C. Descriptive Low-Supervision Split Averages (20 overlapping splits — *not* independent query-level tests)

| Benchmark & Pair | Budget | Std RRF (`k=60`) | Joint WRRF (2p) | Mass-Norm (2p) | PN-AC-RRF (2p) | RRF-CC (3p) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SciFact `BM25+Char`** | `n=5` | 0.6529 | 0.6533 | 0.6570 | **0.6665** | 0.6599 |
| **SciFact `BM25+Char`** | `n=10` | 0.6526 | 0.6583 | 0.6605 | **0.6671** | 0.6621 |
| **NFCorpus `BM25+Char`** | `n=5` | 0.3141 | 0.3142 | 0.3152 | **0.3177** | 0.3143 |
| **NFCorpus `BM25+Char`** | `n=10` | 0.3145 | 0.3141 | 0.3141 | **0.3178** | 0.3133 |
| **Simulator `Spec+Gen`** | `n=5` | 0.4980 | 0.5157 | 0.5183 | **0.5291** | 0.5270 |
| **Simulator `Spec+Gen`** | `n=10` | 0.4979 | 0.5190 | 0.5212 | **0.5418** | 0.5387 |

### Honest Scientific Takeaway

Once statistical testing is restricted to **non-overlapping query-level out-of-fold predictions** and NFCorpus uses **graded `nDCG@10`**:

1. **On the specialist+generalist simulator**, PN-AC-RRF clearly outperforms `Joint WRRF`, `Unnorm AC-RRF`, and `Mass-Norm AC-RRF` (`+0.0188` to `+0.0190 MAP`, `p_holm = 0.0012`) while coming within `0.0023` of 3-parameter `RRF-CC`.
2. **On balanced real BEIR pairs (`BM25+Char`)**, PN-AC-RRF reliably beats `Std RRF(k=60)` and `WRRF(k=60)` on SciFact (`+0.0224` and `+0.0184`, `p_holm ≤ 0.0290`) and matches `Mass-Norm` and `RRF-CC` with 1 fewer parameter (no claim of superiority over `Mass-Norm` or `RRF-CC` survives query-level Holm correction on SciFact or NFCorpus).
3. **On strongly asymmetric real BEIR pairs (`BM25+LSA`)**, PN-AC-RRF **significantly degrades** below `Unnorm AC-RRF`, `Mass-Norm AC-RRF`, and `RRF-CC` on both SciFact (`-0.0267` to `-0.0292`, `p_holm = 0.0050`) and NFCorpus (`-0.0192` to `-0.0196`, `p_holm = 0.0024`), because equal rank-1 parity cannot suppress rank-1 errors from a much weaker retriever.

---

## 3. Matched Decorrelation-RRF Ablation (All 5 Retrievers)

Comparing `Decorr-RRF(k, γ)` against **matched `Std RRF(k)`** (`γ = 1.0`, query-level paired bootstrap, Holm-Bonferroni across `k`):

| Dataset (metric) | `k=5` Std → `γ=1.0` (`p_holm`) | `k=10` Std → `γ=1.0` (`p_holm`) | `k=60` Std → `γ=1.0` (`p_holm`) | Correlation `bm25↔lsa` |
| --- | :---: | :---: | :---: | ---: |
| **Controlled Synthetic Text** *(MAP)* | `0.4040 → 0.4293` (**`+0.0254`**, `0.0008`) | `0.3951 → 0.4212` (**`+0.0261`**, `0.0008`) | `0.3770 → 0.3924` (**`+0.0154`**, `0.0012`) | `-0.096` *(equal strength)* |
| **BEIR NFCorpus** *(graded nDCG@10)* | `0.2998 → 0.3059` (`+0.0060`, `0.2130`) | `0.2957 → 0.2974` (`+0.0017`, `0.6143`) | `0.2871 → 0.2765` (**`-0.0106`**, `0.0056`) | `-0.048` *(weak LSA)* |
| **BEIR SciFact** *(nDCG@10)* | `0.6304 → 0.6308` (`+0.0005`, `0.9429`) | `0.6203 → 0.6145` (`-0.0058`, `0.6295`) | `0.5983 → 0.5752` (**`-0.0230`**, `0.0064`) | `-0.159` *(weak LSA)* |

**The "Weak-Orthogonal Trap":** Naive inverse-redundancy weighting boosts equal-strength synthetic ensembles across all `k`, but on real BEIR datasets the most orthogonal retriever (`lsa_semantic`) is also the weakest — so blind decorrelation boosts noise and degrades `nDCG@10` at `k=60`.

---

## 4. Limitations & Next Steps

1. **No neural dense retrievers yet:** Testing `BM25` + `MiniLM` / `BGE-small` / `E5-small` on SciFact and NFCorpus is the decisive next step, because both retrievers are **strong AND diverse** (removing the weak-`LSA` confound).
2. **Additional BEIR datasets:** Extend to `FiQA`, `ArguAna`, and `TREC-COVID`.
3. **Quality-aware decorrelation:** Combine unsupervised redundancy weighting with a lightweight quality proxy to avoid the weak-orthogonal trap.

## Reproducibility

```bash
cd retrieval/reciprocal-rank-fusion/experiments
python3 reviewer_validation.py   # Runs BEIR SciFact/NFCorpus (graded nDCG@10), 5-fold OOF bootstrap, RRF-CC, MV-AC-RRF
python3 run_experiments.py       # Earlier 6-direction controlled sweep
python3 ablation_deep_dive.py    # Earlier 5-seed simulator & crossover sweep
```
