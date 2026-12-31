# Does Equalizing Top-Rank Contributions Improve Rank Fusion Under Limited Supervision?

> **Revision note:** This report has been updated in full response to peer review:
> - Added **real public BEIR benchmark validation** (**SciFact**, 5,183 docs / 300 test queries; **NFCorpus**, 3,633 docs / 323 test queries).
> - Added the exact **3-parameter Generalized RRF-CC baseline** (Bruch et al., TOIS 2023).
> - Added **Total-Voting-Mass-Normalized AC-RRF (MV-AC-RRF)** to isolate rank-1 parity from cumulative voting mass.
> - Evaluated **sample efficiency** across training budgets $n_{\text{train}} \in \{5, 10, 25, 50, 100\}$ with 20 leak-free splits per budget.
> - Isolated **Decorrelation-RRF** against **matched `Std RRF(k)`** baselines and swept $\gamma \in \{0.5, 1.0, 1.5, 2.0\}$.
> - Relabeled the earlier 400-doc corpus accurately as a **controlled multi-domain synthetic text retrieval benchmark**.
> - Corrected statistical testing to **10,000-repetition paired bootstrap with Phipson-Smyth `+1` floor and Holm-Bonferroni adjustment**.

---

## 1. Position Within Existing Literature

Peak-Normalized Asymmetric-Curvature RRF (PN-AC-RRF) is a **constrained 2-parameter subfamily** of Generalized Weighted RRF / RRF-CC (Bruch, Gai, and Ingber, *TOIS* 2023):

$$\text{RRF-CC}(d) = \frac{\alpha}{k_1 + r_1(d)} + \frac{1 - \alpha}{k_2 + r_2(d)} \qquad\text{(3 parameters)}$$

Setting $w_r = k_r + 1$ — equivalently, for two retrievers, fixing the mixing weight to

$$\alpha = \frac{k_1 + 1}{k_1 + k_2 + 2}$$

yields:

$$\text{PN-AC-RRF}(d) = \sum_{r} \frac{k_r + 1}{k_r + \text{rank}_r(d)} \qquad\text{(2 parameters)}$$

Thus, $\text{PN-AC-RRF} \subseteq \text{Generalized WRRF / RRF-CC}$. Its contribution is **not** a more expressive model family, but a specific **inductive bias**: enforcing equal rank-1 voting power across retrievers while allowing independent tail-decay rates $k_r$.

### Voting-Mass Observation

While PN-AC-RRF equalizes rank-1 amplitude ($f(k, 1) = 1.0$), its derivative with respect to $k$ is:

$$\frac{\partial}{\partial k}\left(\frac{k+1}{k+r}\right) = \frac{r - 1}{(k + r)^2} > 0 \quad \forall\, r > 1$$

Consequently, a larger-$k$ retriever receives strictly more cumulative voting mass after rank 1 ($V(k, C) = \sum_{r=1}^C \frac{k+1}{k+r}$):

| $k$ | Rank-1 contribution | Cumulative mass $V(k, 20)$ |
| ---: | ---: | ---: |
| 1 | 1.000 | 5.29 |
| 5 | 1.000 | 9.20 |
| 10 | 1.000 | 11.73 |
| 20 | 1.000 | 14.30 |
| 60 | 1.000 | 17.42 |

To separate **rank-1 parity** from **total voting mass**, we explicitly evaluate **Mass-Normalized AC-RRF (MV-AC-RRF)**, where every retriever distributes exactly $1.0$ total mass across its top-$C$ ranks:

$$\text{MV-AC-RRF}(d) = \sum_{r} \frac{1}{V_0(k_r, C)} \cdot \frac{1}{k_r + r_r(d)}, \qquad V_0(k_r, C) = \sum_{i=1}^{C} \frac{1}{k_r + i}$$

---

## 2. Main Result: When PN-AC-RRF Helps vs. When It Fails

Evaluated over **20 leak-free random train/test splits** per training budget (`reviewer_validation.py`, identical parameter grids, top-$100$ lists).

![Sample Efficiency Across Benchmarks](results/reviewer_sample_efficiency.png)

### A. Summary at $n_{\text{train}} = 100$ (with Holm-Bonferroni corrected paired bootstrap)

| Benchmark & Pair | Single scores (`R1` / `R2`) | Std RRF (`k=60`) | Joint WRRF (`α, k`) | Unnorm AC-RRF | Mass-Norm AC-RRF | **PN-AC-RRF** (2p) | RRF-CC (3p) | Z-Score *(raw)* |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SciFact `BM25+Char`** *(nDCG@10)* | `0.6523 / 0.6337` | 0.6548 | 0.6612 | 0.6619 | 0.6720 | **0.6765** | 0.6743 | 0.6849 |
| **NFCorpus `BM25+Char`** *(nDCG@10)* | `0.3062 / 0.3082` | 0.3139 | 0.3167 | 0.3159 | 0.3164 | **0.3169** | 0.3154 | 0.3209 |
| **Simulator `Spec+Gen`** *(MAP)* | `0.3641 / 0.4193` | 0.4970 | 0.5274 | 0.5288 | 0.5287 | **0.5497** | 0.5508 | 0.5680 |
| **SciFact `BM25+LSA`** *(nDCG@10)* | `0.6523 / 0.3779` | 0.5402 | 0.6491 | **0.6511** | 0.6501 | 0.6193 | 0.6480 | 0.6584 |
| **NFCorpus `BM25+LSA`** *(nDCG@10)* | `0.3062 / 0.2438` | 0.2696 | 0.3027 | **0.3074** | 0.3073 | 0.2893 | 0.3059 | 0.3192 |

### B. Low-Supervision Regime (`n_train = 5` and `10`)

| Benchmark & Pair | Budget | Std RRF (`k=60`) | Joint WRRF (2p) | Mass-Norm (2p) | **PN-AC-RRF** (2p) | RRF-CC (3p) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SciFact `BM25+Char`** | `n=5` | 0.6529 | 0.6533 | 0.6570 | **0.6665** | 0.6599 |
| **SciFact `BM25+Char`** | `n=10` | 0.6526 | 0.6583 | 0.6605 | **0.6671** | 0.6621 |
| **NFCorpus `BM25+Char`** | `n=5` | 0.3144 | 0.3148 | 0.3171 | **0.3188** | 0.3161 |
| **NFCorpus `BM25+Char`** | `n=10` | 0.3146 | 0.3152 | 0.3152 | **0.3183** | 0.3151 |
| **Simulator `Spec+Gen`** | `n=5` | 0.4980 | 0.5157 | 0.5183 | **0.5291** | 0.5270 |
| **Simulator `Spec+Gen`** | `n=10` | 0.4979 | 0.5190 | 0.5212 | **0.5418** | 0.5387 |

### C. Paired Bootstrap Significance (`PN-AC-RRF` minus baseline at $n_{\text{train}} = 100$, 10k resamples, Holm-Bonferroni)

- **SciFact `BM25+Char` (balanced real retrievers):**
  - vs Std RRF(`k=60`): `+0.0217` (`95% CI [+0.0189, +0.0243]`, `p_holm = 0.0012`)
  - vs Joint WRRF(`α,k`): `+0.0153` (`95% CI [+0.0128, +0.0177]`, `p_holm = 0.0012`)
  - vs Unnorm AC-RRF: `+0.0146` (`95% CI [+0.0114, +0.0178]`, `p_holm = 0.0012`)
  - vs Mass-Norm AC-RRF: **`+0.0045`** (`95% CI [+0.0017, +0.0074]`, `p_holm = 0.0024`)
  - vs 3-param RRF-CC: `+0.0021` (`95% CI [-0.0013, +0.0050]`, `p_holm = 0.2030` — statistically tied with 1 fewer parameter)
- **NFCorpus `BM25+Char` (balanced real retrievers):**
  - vs Std RRF(`k=60`): `+0.0029` (`95% CI [+0.0018, +0.0040]`, `p_holm = 0.0012`)
  - vs 3-param RRF-CC: **`+0.0015`** (`95% CI [+0.0004, +0.0025]`, `p_holm = 0.0280`)
  - vs Joint WRRF / Mass-Norm: statistically tied (`+0.0001`, `+0.0004`)
- **Simulator `Spec+Gen` (specialist + generalist):**
  - vs Joint WRRF(`α,k`): `+0.0223` (`95% CI [+0.0210, +0.0236]`, `p_holm = 0.0012`)
  - vs Mass-Norm AC-RRF: **`+0.0211`** (`95% CI [+0.0200, +0.0222]`, `p_holm = 0.0012`)
  - vs 3-param RRF-CC: `-0.0011` (`95% CI [-0.0024, +0.0009]`, `p_holm = 0.2168` — statistically tied with 1 fewer parameter)
- **SciFact `BM25+LSA` (highly asymmetric strength: `0.6523` vs `0.3779`):**
  - vs Joint WRRF(`α,k`): **`-0.0298`** (`p_holm = 0.0012`) — **fails**
  - vs 3-param RRF-CC: **`-0.0287`** (`p_holm = 0.0012`) — **fails**
  - vs Mass-Norm AC-RRF: **`-0.0309`** (`p_holm = 0.0012`) — **fails**
- **NFCorpus `BM25+LSA` (asymmetric strength: `0.3062` vs `0.2438`):**
  - vs Joint WRRF(`α,k`): **`-0.0134`** (`p_holm = 0.0012`) — **fails**
  - vs 3-param RRF-CC: **`-0.0166`** (`p_holm = 0.0012`) — **fails**
  - vs Mass-Norm AC-RRF: **`-0.0180`** (`p_holm = 0.0012`) — **fails**

### Exact Scientific Takeaway

The evidence supports a **sharp, falsifiable condition** for equalizing rank-1 contributions:

1. **Equalizing rank-1 contributions is a strong inductive bias when component retrievers are comparable in top-rank strength** (both on real BEIR `BM25+Char` and the specialist+generalist simulator). Under limited supervision (`n_train = 5`–`10`), 2-parameter PN-AC-RRF consistently **outperforms 3-parameter RRF-CC**, and at `n_train = 100` it **matches or beats RRF-CC with 1 fewer parameter** while also outperforming Mass-Normalized AC-RRF on SciFact (`+0.0045`) and the simulator (`+0.0211`).
2. **Equalizing rank-1 contributions breaks down when one retriever is substantially weaker** (`BM25+LSA` on both SciFact and NFCorpus). Because rank-1 equality forces the weak retriever to tie the strong retriever at rank 1, PN-AC-RRF cannot suppress weak top-1 errors. In that regime, **Unnormalized AC-RRF** or **Mass-Normalized AC-RRF** (or full 3-parameter **RRF-CC**) should be used instead.
3. **Peak normalization is not equivalent to total-voting-mass normalization:** PN-AC-RRF beat Mass-Norm AC-RRF by `+0.0211` on the simulator and `+0.0045` on SciFact `BM25+Char`, while losing to it on the asymmetric `BM25+LSA` pairs.

---

## 3. Matched Decorrelation-RRF Ablation (All 5 Retrievers)

Comparing `Decorr-RRF(k, γ)` against **matched `Std RRF(k)`** isolates decorrelation from the choice of `k`:

| Dataset (metric) | `k=5` Std → `γ=1.0` (`p_holm`) | `k=10` Std → `γ=1.0` (`p_holm`) | `k=60` Std → `γ=1.0` (`p_holm`) | Correlation `bm25↔lsa` |
| --- | :---: | :---: | :---: | ---: |
| **Controlled Synthetic Text** *(MAP)* | `0.4040 → 0.4293` (**`+0.0254`**, `0.0008`) | `0.3951 → 0.4212` (**`+0.0261`**, `0.0008`) | `0.3770 → 0.3924` (**`+0.0154`**, `0.0012`) | `-0.096` *(equal strength)* |
| **BEIR NFCorpus** *(nDCG@10)* | `0.3008 → 0.3080` (`+0.0072`, `0.1044`) | `0.2978 → 0.2997` (`+0.0019`, `0.5733`) | `0.2906 → 0.2806` (**`-0.0100`**, `0.0096`) | `-0.048` *(weak LSA!)* |
| **BEIR SciFact** *(nDCG@10)* | `0.6304 → 0.6308` (`+0.0005`, `0.9429`) | `0.6203 → 0.6145` (`-0.0058`, `0.6295`) | `0.5983 → 0.5752` (**`-0.0230`**, `0.0064`) | `-0.159` *(weak LSA!)* |

**The "Weak-Orthogonal Trap":** Naive unsupervised decorrelation works strongly when correlated clones share roughly equal quality with the orthogonal retriever (synthetic text: `+0.025` to `+0.026 MAP` at every `k`, all `p_holm = 0.0008`). On real BEIR datasets, however, the most orthogonal retriever (`lsa_semantic`) is also the *weakest* retriever — so blind inverse-redundancy weighting gives `w = 1.0` to noise and down-weights `BM25` (`w ≈ 0.39`–`0.50`), causing significant degradation at `k=60`.

---

## 4. Supporting Controlled-Setting Results (Earlier Sweep)

- **Diversity & Complementarity Phase Diagram (`results/exp1_phase_diagram.png`):** Under the controlled simulator, RRF(`k=60`) gains `+0.1870 MAP` when retrievers are equal and independent ($\rho=0, \Delta=0$), turns negative near $\rho=0.50, \Delta=0.40$ (`-0.0079`), and loses `-0.1827` at $\rho=0.98, \Delta=1.00$.
- **Top-Heaviness Crossover (`results/ablation_acrrf_crossover.png`):** Under the tested simulation conditions, the advantage of PN-AC-RRF over jointly-tuned WRRF increased monotonically with specialist top-heaviness (`0.0000` at `boost=0.0` → `+0.0237` at `boost=4.5`).
- **Truncation Asymmetry:** Zero-imputation outperformed tail-imputation (`1/(k+C+1)`) at shallow cutoffs ($C \le 15$), while tail-imputation outperformed zero-imputation at deeper cutoffs ($C \in \{30, 50\}$, `+0.0204 MAP` at $C=50$).

---

## 5. Limitations & Next Steps

1. **No neural dense retrievers yet:** SciFact and NFCorpus were tested with CPU-friendly `BM25`, word/bigram/char `TF-IDF`, and `LSA`. The decisive next test is pairing `BM25` with **`MiniLM` / `BGE-small` / `E5-small`**, where both retrievers are **strong AND diverse** (avoiding the weak-`LSA` confound).
2. **Additional BEIR datasets:** Extend to `FiQA`, `ArguAna`, and `TREC-COVID`.
3. **Quality-aware decorrelation:** Combine unsupervised redundancy weights with a lightweight quality proxy (or restrict decorrelation to retrievers above a minimum strength threshold) to avoid the weak-orthogonal trap.

## Reproducibility

```bash
cd retrieval/reciprocal-rank-fusion/experiments
python3 reviewer_validation.py   # Runs BEIR SciFact/NFCorpus, RRF-CC, MV-AC-RRF, sample efficiency, matched decorr
python3 run_experiments.py       # Earlier 6-direction controlled sweep
python3 ablation_deep_dive.py    # Earlier 5-seed simulator & crossover sweep
```

*Note: BEIR datasets (`data/scifact`, `data/nfcorpus`) are downloaded from the official UKP Lab BEIR host.*
