# When Does Equal Peak Voting Fail? A Low-Supervision Study of Constraints in Reciprocal Rank Fusion

**V6 protocol 1.0 · Frozen locally on 31 December 2026 before implementation.** This is a prospective design, with no V6 outcomes. The [V5 review](LITERATURE_REVIEW.md) and the supplied follow-up assessment informed the design. All three V5 collections are development data. The design choices below are commitments for this study, including the practical threshold. They do not follow from an observed V6 effect.

## 1. Question and claim boundary

Can ten labeled queries tell us whether relaxing equal peak voting improves nDCG@10 on unseen queries, beyond what retriever quality and overlap already predict?

The decision is made **once per collection and retriever pair**. Each strategy receives the same ten queries with all available judgments, including grades. The fitted rule applies unchanged to every remaining query. Ten queries can involve many document judgments. Report counts of judged and positive documents per query, the total number of query–document judgments, and the separate development-label cost.

**Primary hypothesis H1.** A linear selector with early-rank and relevance-disagreement features yields higher collection-macro test nDCG@10 than the otherwise identical quality-and-overlap selector. The directional null is a nonpositive average gain on this fixed panel. Section 6 specifies the evidence required to support H1.

**Secondary hypotheses.** H2 predicts greater benefit from relaxing peaks as the absolute P@3 gap increases, controlling for overall quality and overlap. H3 predicts that relaxing peaks increases sensitivity to which ten labels are sampled. A larger training optimum follows from nesting and provides no evidence for either generalization or lower bias. Report H2 and H3 as descriptive mechanism checks. Neither can rescue a failed H1.

### Why this question remains worth testing

The [generalized RRF equation](https://arxiv.org/pdf/2210.11934#page=24), [performance-based weights](https://lintool.github.io/robust04-analysis-papers/1-s2.0-S0306457309000223-main.pdf), [prediction from system characteristics](https://doi.org/10.1016/j.ipm.2005.08.004) and [selective fusion](https://ciir-publications.cs.umass.edu/getpdf.php?id=971) already exist. A targeted follow-up search for equal peaks, small-sample WRRF, fusion risk and cross-collection prediction found two especially close preprints.

- [Ma et al.](https://arxiv.org/abs/2610.24341) study query-specific weight optima, often intervals. This motivates explicit tie rules. Here the target is the realized utility of a decision shared by future queries.
- [Chauhan & Agarwal, The Fusion Tax](https://arxiv.org/abs/2610.30612) report weak cross-corpus transfer of query-level failure predictions and harm associated with retriever imbalance. Their comparison includes fusion versus a component. Our primary contrast holds both components and their decay constants fixed. Quality imbalance alone would repeat an existing observation.

These abstract-level checks establish overlap. Priority for the exact ten-query question remains unverified. The follow-up assessment reports 350 forced top ties among 19,860 query-pair observations, only 61 with different recorded grades. These supplied counts were not independently reproduced. They motivate measuring changes throughout the top ten. Query-pair observations share both queries and retrievers.

## 2. Locked data and retrieval

Use the [BEIR release archives and published checksums](https://github.com/beir-cellar/beir#-available-datasets). Use only test qrels for the six target collections. The following are custom support/evaluation partitions, so their scores are not official full-test BEIR results.

| Role | Collection | Partition |
|---|---|---|
| Development | SciFact, NFCorpus, ArguAna | V5 train/test, dev/test and seed-42 half split respectively, as in [the frozen loader](experiments/v5_validation.py). Sample support from the first part and compute development responses on the second. |
| Confirmation | FiQA-2018 (`fiqa`) | Financial QA |
| Confirmation | `scidocs` | Scientific citation retrieval |
| Confirmation | `quora` | Duplicate questions |
| Confirmation | `cqadupstack/android` | Android forum only, one collection |
| Confirmation | `trec-covid` | Biomedical search, 50 official topics |
| Confirmation | `webis-touche2020` | Argument retrieval, 49 official topics |

The last column identifies the task for confirmation rows. Use the same partition rule for all six. Keep qids with qrels, remove equal query/document IDs from judgments and candidates, and group identical query text after Unicode NFKC, case folding and whitespace collapse. Retain the lexicographically first UTF-8 qid per group. Remove development support texts appearing in development evaluation and exclude target texts already used in development. Across targets assign duplicate texts to the first collection in table order. Record every exclusion. For development, retain the V5 split boundaries and apply the same text grouping within each partition. Keep zero-ideal queries with score zero. Never screen by retrieval quality.

**Primary allocation.** Sort eligible qids by ascending hexadecimal SHA-256 of the UTF-8 string `v6.1|collection|0|qid`, replacing collection with the lowercase backticked collection ID in the table (including the slash for Android) and qid with its exact string. Break hash ties by qid. The first ten form support, all others evaluation. Share the ten across every method and pair. Seal all six primary decisions before exposing any target evaluation grades. A separate data preparation step may read qid membership and check partition integrity without exposing grades. Require at least 25 evaluation queries in every collection. Missing data or a failed integrity check makes confirmation incomplete. No substitute collections.

**Development pairs.** Use every unordered pair of the six V5 retrievers in their [original order](experiments/v5_validation.py), with original parameters and seed 42. Rebuild ID-filtered lists before truncation. Fit selectors only on these three collections and 15 pairs per collection.

**Confirmation pairs.** Use the following three retrievers in order, with pairs AB, AC and BC. Each pair contains a family withheld from selector training. BC tests two unseen families. This split concerns selector training only. Pretraining exposure cannot be excluded.

- A is the frozen V5 default BM25 with its tokenizer and parameters.
- B is [sentence-transformers/msmarco-MiniLM-L6-cos-v5](https://huggingface.co/sentence-transformers/msmarco-MiniLM-L6-cos-v5), attention-mask mean pooling, L2 normalization and exact cosine search.
- C is [naver/splade-cocondenser-ensembledistil](https://huggingface.co/naver/splade-cocondenser-ensembledistil), maximum over unmasked positions of log(1 + ReLU(MLM logits)) per vocabulary term, exact sparse dot product for queries and documents.

Use title then body separated by a space, trim outer whitespace, and use plain query text. Use native neural tokenizers, right truncation at 256 tokens including special tokens, evaluation mode and float32. Pin the latest model revisions published by the freeze date and record resolved hashes before scoring. No fine-tuning or reranking. Rank descending, then ascending UTF-8 document ID. Remove self IDs and duplicates and replenish to 100 distinct documents per list, or all eligible documents if fewer. Use the union with zero vote for absence. Cache scores and ranks.

## 3. One controlled choice

Let $v_i=(k_i+1)/(k_i+r_i)$ for a present document at one-based rank $r_i$. Let $K=\{1,5,10,20,60\}$. All tuning maximizes mean support nDCG@10.

1. **E, equal peaks.** Choose the best ordered pair in $K^2$ for $(v_1+v_2)/2$. Resolve exact objective ties by the lexicographically smallest offset pair.
2. **R, relaxed peaks.** Keep E’s offsets. Choose $p$ from 0.1 through 0.9 in steps of 0.1 for $p v_1+(1-p)v_2$. Prefer the tied weight closest to 0.5, then the smaller weight. R can reproduce E. Both retrievers always participate.

This parameterization expresses the existing RRF-CC score up to positive scale, with first coefficient $a=p(k_1+1)/[p(k_1+1)+(1-p)(k_2+1)]$. Only the allowed peak ratio changes. R spends eight additional evaluations. The estimand includes the cost of estimating that extra weight after tuning E. It does not identify the effect of globally reoptimizing all three parameters.

Use float64 for fusion and metrics, round final document scores and tuning means to 12 decimal places for tie comparisons, and break document ties by ascending UTF-8 ID. Record tie counts and chosen settings. Use the same rule for all baselines, preferring smaller offsets first and weights nearest one half next. Never average test performance to select an optimum.

## 4. Predictors and training

For each development collection use 100 support draws, replacing the hash index 0 by decimal integers 0 through 99 without padding, within its support partition, using collection IDs `scifact`, `nfcorpus` and `arguana`. For each pair and draw fit E and R on ten queries. The response is mean development-evaluation nDCG@10 of R minus E. Fit the following three nested models once. Each has 4,500 dependent training rows, with equal weight for each collection, pair and draw. The rows provide no independent replication for inference.

| Selector | Inputs, computed solely from the ten support queries |
|---|---|
| Q | Mean of the two individual mean nDCG@10 scores and their absolute difference |
| QO, primary comparator | Q plus mean per-query Jaccard overlap of top-ten document sets |
| QO+, primary challenger | QO plus absolute difference in mean P@3, exclusive relevant coverage and early crossover strength |

Use grade greater than zero for binary relevance. P@3 divides by three. Exclusive coverage is the fraction of support queries where exactly one list has any relevant document in its top ten. For each depth 1, 3, 5 and 10 compute the mean difference $D_j$ in cumulative relevant counts between lists. Early crossover strength is $\max(0,\min(\max_j D_j,-\min_j D_j))$. All inputs are symmetric. No collection IDs, retriever identities, evaluation statistics or extra unlabeled target queries enter the selector.

Use ordinary least squares with intercept, minimum-norm solution after development-only centering and population standardization. Drop zero-variance columns and use a relative singular-value cutoff of $10^{-12}$. Freeze coefficients, means and scales before target support access. Choose R only for a predicted difference strictly above zero, otherwise E. No threshold search, feature selection, calibration or within-target refitting. Record extrapolation beyond development feature ranges without clipping.

## 5. Baselines and diagnostic comparisons

Report each strategy on the same evaluation queries. The primary selector only chooses E or R.

| Strategy | Frozen rule |
|---|---|
| Always E, always R | Deploy each action independently of the selector |
| Support winner | R if its support mean strictly exceeds E, otherwise E. With the tie rule this is equivalent to always R. Report as a check, never as independent evidence. |
| Q, QO, QO+ | Section 4 |
| Best single | Higher support nDCG@10, first retriever on ties |
| Standard and tuned RRF | Equal coefficients with shared offset 60 or best shared offset in K |
| Joint WRRF | Shared offset in K and first raw coefficient 0 to 1 in steps of 0.1, including endpoints |
| Full RRF-CC | All 25 offset pairs and peak weights 0 to 1 in steps of 0.1, including endpoints |
| Reliability-weighted PN | Peak votes proportional to smoothed P@1, (hits + 1)/12, choose offsets in K² |
| Score interpolation | Per-list min–max scaling over returned documents, constant lists receive one, missing scores zero. Search weights 0 to 1 in steps of 0.1. At endpoints return the active list exactly for all methods. |
| Two-action oracle | Higher evaluation mean of E and R per collection-pair after support fitting. No per-query hindsight. |

Report grid sizes, distinct support rankings and endpoint use. To remove offset search as a secondary sensitivity, repeat the E versus R contrast with both offsets fixed at 60. Do not refit the selectors for this check. The broader grids provide context only.

## 6. Evaluation and decision rule

Use linear gain and discount $1/\log_2(r+1)$ through rank ten. Unjudged documents receive zero, with ideal DCG computed from all eligible judgments. Average over evaluation queries, then equally over three pairs, then equally over six collections. Define $d_c$ as the within-collection QO+ minus QO difference and $D$ as the mean of those six values. A positive D is also the reduction in mean regret relative to the same two-action oracle. Report unrounded differences for decisions.

**H1 passes only if all conditions hold.**

- $D$ is at least **0.002 absolute nDCG@10**, a proposed smallest worthwhile gain of 0.2 points on a 100-point scale.
- The lower endpoint of the paired 95% interval below exceeds zero.
- At least four of six collection differences are positive, and the mean difference for each of AB, AC and BC across collections is positive.

This is a decision rule for the specified panel. A separate practical recommendation requires QO+ also to beat always E, always R, best single and joint WRRF on the macro mean. Otherwise describe any gain as incremental prediction evidence only. No significance claim for secondary comparisons.

**Uncertainty.** With NumPy PCG64 seed 6100, generate 10,000 paired bootstrap replicates. In each replicate and collection in table order, sample its evaluation qids sorted by ID with replacement at the original size. Use identical sampled indices across all pairs and methods. Keep primary support and fitted policies fixed. Recompute D and take linearly interpolated 2.5th and 97.5th percentiles. This interval conditions on the six collections, learned selectors and ten observed labels per target. It cannot establish generalization to a population of collections. Also report each collection, each pair type and all six leave-one-collection-out means. Never count the 18 pairs or repeated draws as independent studies.

**Secondary reporting.** Show mean oracle regret, proportion choosing R, decision agreement with the oracle excluding exact ties, counts of ties and selector disagreements, and the nDCG loss on wrong decisions. For H2 report the P@3-gap coefficient from an OLS regression of the 18 primary realized R-minus-E differences on QO and that gap, using the same scaling procedure fitted to these rows for description only. Mark a nonidentifiable coefficient unavailable.

**Label sensitivity after primary lock.** Only after archiving primary results, repeat support selection with hash indices 1–99 on each target and evaluate each time on its complement. For H3, restrict within each collection to queries held out on at least two draws. For each such query and pair compute the sample variance of its nDCG@10 under each action across draws where held out. Average R variance minus E variance in the primary order. Report the distribution of D across draws. These simulations collectively expose more than ten labels and cannot replace the primary result.

**Mechanism audit.** For primary E and R record top-ten set changes, order-only changes, and no change. Attribute DCG differences document by document using zero discount beyond ten, dividing by the same ideal DCG. Group contributions by membership in both top-100 lists versus one, then by whether the document is a forced-tie leader. A forced tie requires distinct first documents each absent from the opposite top 100. Check that contributions sum to the observed change, including zero-ideal cases. Report both forced-tie incidence and differing recorded grades. This decomposition is descriptive.

## 7. Integrity and stopping rules

Before viewing target outcomes, archive the protocol digest, source revision, data and model checksums, software versions, support IDs, development coefficients and all primary action choices. Verify split disjointness, support-only fitting, candidate replenishment, equal-offset equivalence, endpoint identity, tie reproducibility and R’s nested training optimum. Cross-check nDCG@10 against pytrec_eval ndcg_cut_10 using unique decreasing scores encoding the chosen order, with absolute tolerance $10^{-8}$. Confirm that permuting hidden grades cannot affect fitted actions.

Run the full panel once. Archive evaluation metrics for all six primary allocations before any secondary label draws. No interim selection, optional stopping or changing datasets after inspection. On a failed check, suspend interpretation, preserve the failed run, document the defect and rerun every affected method after correction. A changed hypothesis, data panel, feature set or success rule requires a dated amendment and fresh confirmation if outcomes were seen. Publish the full table even for negative results.

If the interval lies below the practical threshold, report evidence against a gain of that size conditional on this panel. If it spans the threshold or consistency fails, report the uncertainty or heterogeneity explicitly. If the oracle cannot improve on QO by 0.002, report inadequate decision headroom. If selectors never disagree, report no observed decision difference. None of these outcomes establishes universal equivalence.
