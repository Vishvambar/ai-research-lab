# When does equal peak voting fail?

**Literature review and V5 milestone record · 31 December 2026**

V5 is frozen at `d4d6e42d0536c07948fbf564ff195e38e1e882e1` (local tag `v5-exploratory`). The [historical findings](experiments/FINDINGS.md), [evaluation code](experiments/v5_validation.py) and [saved results](experiments/results/v5_validation.json) describe exploratory work. This review makes no changes to them.

**Recommendation.** Position the study as an investigation of the cost of forcing two retrievers to cast equal maximum votes. Prior work already covers asymmetric reciprocal decay, performance-based weights, prediction of fusion gains and choosing whether to fuse. The strongest unresolved question in this sample of papers is whether a small labeled sample can identify pairs for which the equal-peak constraint hurts held-out ranking quality, beyond what relative system quality and overlap already predict. V5 does not establish that it can.

## What the constraint buys and costs

Write $r_i$ for a one-based rank and assign zero contribution to missing documents. With the first retriever receiving weight $a$, the generalized score is

$$F(d)=a/(k_1+r_1)+(1-a)/(k_2+r_2).$$

[Bruch, Gai and Ingber, Eq. 10](https://arxiv.org/pdf/2210.11934#page=24) use the opposite weight convention. Multiplying every score for a query by the same positive constant preserves ordering and ties. The following relationships are exact under common candidate and missing-rank rules.

| Method | Restriction on F | Consequence |
|---|---|---|
| Standard RRF | $k_1=k_2=k$, $a=1/2$ | Both peak and decay coincide. |
| Joint weighted RRF (WRRF) | $k_1=k_2=k$, free $a$ | Peak ratio is $a/(1-a)$ for interior weights. Endpoints select one system. |
| Asymmetric unweighted RRF | $a=1/2$, free offsets | Increasing one offset lowers its peak while flattening relative decay. |
| Peak-normalized asymmetric RRF (PN) | $a=(k_1+1)/(k_1+k_2+2)$ | Each rank-one contribution is one after common rescaling. Half-height occurs at rank $k_i+2$. |
| Reliability-weighted PN | $u_i=q_i^β(k_i+1)$, $a=u_1/(u_1+u_2)$ | Peak ratio becomes $(q_1/q_2)^β$. V5 uses positive floors and $β=1$. |

The PN row follows by solving $a/(k_1+1)=(1-a)/(k_2+1)$. The reliability row follows by dividing the two raw coefficients by their sum. Reliability weighting can move outside V5’s **finite** RRF-CC grid even though it stays inside the continuous family. The 155-entry grid includes every one of the 25 PN settings. Training maxima therefore favor or tie the larger family by construction. Test performance has no such guarantee. Joint WRRF has 55 grid entries, including repeated single-system rankings at its endpoints. Two free parameters alone do not equalize search effort.

**A diagnostic example.** Suppose A and B name different top documents and neither document occurs in the other list. PN ties them for every choice of offsets. WRRF with $a=0.8$ gives A’s document four times the vote. If A’s document also appears at rank 20 in B, PN gives it an extra positive vote and breaks the tie. Thus a quality gap has different implications depending on shared candidates. Equal peaks also leave total influence unequal. At rank 10 the PN vote is 2/11 for $k=1$ and 61/70 for $k=60$. A flatter list contributes more total mass at every common cutoff above one.

## How the literature was selected

This is a targeted narrative review. Web searches covered scholarly articles, author PDFs, publisher records and arXiv through the review date. Search terms included “RRF-CC”, “peak-normalized reciprocal rank fusion”, “weighted reciprocal rank fusion”, “probabilistic data fusion”, “assigning appropriate weights”, “query performance prediction fusion”, “selective fusion”, “output dissimilarity” and “performance prediction of data fusion”. Older metasearch terminology matters because the prediction question predates RRF. Inclusion required a concrete voting rule, reliability measure, selection target or test of fusion success relevant to V5. General RAG system descriptions and implementation tutorials were excluded.

The 13 entries below distinguish full-text evidence from abstracts or article previews. Preprint results are provisional. The search cannot establish priority or rule out a differently named equivalent. Reported metrics come from distinct experiments and should not be pooled.

### 1. Weighted and generalized reciprocal rank fusion

**1 · [Cormack, Clarke & Büttcher, Reciprocal Rank Fusion (SIGIR 2009)](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf)** · Full text, Tables 1–2. The authors sum reciprocal votes with a common offset, choosing 60 in pilot work. On four TREC submission sets RRF beat Condorcet on MAP in all four and CombMNZ in three. A human-assisted TREC 9 run exceeded RRF. This establishes a useful fixed baseline. Many-run agreement and a pilot-selected constant give little guidance about two systems with sharply unequal early precision.

**2 · [Bruch, Gai & Ingber, An Analysis of Fusion Functions for Hybrid Retrieval (TOIS, online 2023)](https://arxiv.org/abs/2210.11934)** · Full text, Eq. 10 and Fig. 12. Their lexical–semantic experiments found parameter sensitivity and strong performance from interpolating normalized retrieval scores in and out of domain. The score mixture stabilized with small training fractions. Adding a free weight to already independent RRF offsets had little overall effect in their comparison. This is the closest mathematical precedent. Their comparison starts from equal coefficients with free offsets, which already allow unequal peaks. V5’s PN comparison starts from equal peaks. The two contrasts can yield different results. A small percentage of training data is also a different budget from ten queries.

**3 · [Ma et al., Optimal Fusion Weights Form Intervals, Not Points (2026)](https://arxiv.org/abs/2610.24341)** · Preprint abstract. For query-specific WRRF, multiple weights often attain the same optimum. Across four datasets and four sparse–dense pairs the authors report 74 of 128 dynamic comparisons beating standard RRF after false-discovery correction. With fixed ranks, each document score is affine in the weight, so order can remain stable between intersections. V5 averages over tied grid optima, which can give wide intervals more influence. Gains over fixed RRF leave open the comparison with a strong tuned global weight and a ten-query budget.

### 2. Rank-dependent voting and relevance probabilities

**4 · [Lillis et al., ProbFuse (SIGIR 2006)](https://arxiv.org/abs/1409.8518)** · Abstract and method description in [SlideFuse](https://arxiv.org/pdf/1410.2634). ProbFuse learns relevance frequencies for each system and rank segment and discounts a segment’s probability by its position in the segment sequence. It surpassed CombMNZ on TREC ad hoc data. A separate curve for each system predates PN. Its empirical segment heights can differ at the top. Sparse segment counts leave open when a fixed reciprocal shape generalizes better.

**5 · [Shokouhi, Segmentation of Search Engine Results for Effective Data-Fusion (ECIR 2007)](https://www.virascience.com/document/b431b97f1a8fd4bf38db3f8d4192935113340a92/)** · Indexed abstract and [independent comparison, Table 2](https://arxiv.org/pdf/1410.2634#page=9). SegFuse partitions rankings into exponentially growing chunks and combines estimated segment relevance with normalized document scores. It reported average-precision gains across testbeds. The wider tail pools observations where fine resolution may be less useful. Its score component prevents attributing gains solely to flexible decay. V5’s sampled cumulative counts do not estimate those local probabilities directly.

**6 · [Lillis et al., Extending Probabilistic Data Fusion Using Sliding Windows (ECIR 2008)](https://arxiv.org/pdf/1410.2634)** · Full text, Tables 2–4. SlideFuse averages estimated positional relevance over a neighborhood and adds the resulting votes across lists. Across five TREC 2004 Web experiments mean MAP was 0.4772 versus 0.3314 for SegFuse and 0.2941 for ProbFuse. Smoothing neighboring ranks addresses a related scarcity problem to V5’s smoothed P@1, but borrows information across positions instead of adding pseudo-counts. Incomplete judgments and a ten-query training sample create different uncertainties.

### 3. Estimating retriever reliability

**7 · [Wu et al., Assigning Appropriate Weights for the Linear Combination Data Fusion Method in Information Retrieval (2009)](https://lintool.github.io/robust04-analysis-papers/1-s2.0-S0306457309000223-main.pdf)** · Full text, power weighting and four TREC groups. The rule $w_i=p_i^t$ uses measured system performance. The authors report favorable group averages against CombSum, CombMNZ and the best component for the tested powers. This directly anticipates the outer factor in reliability-weighted PN. V5 applies it to a normalized reciprocal vote. Neither the power transformation nor a positive mean change establishes which reliability statistic is stable with few judgments.

**8 · [Nuray & Can, Automatic Ranking of Information Retrieval Systems Using Data Fusion (2006)](https://www.sciencedirect.com/science/article/pii/S0306457305000555)** · Article preview. The authors treat top documents from a fused ranking as pseudo-relevant and use them to evaluate systems. They found strong correlations with human-derived rankings on TREC 3, 5, 6 and 7. This provides a label-free analogue of ordering systems by $q_i$. A correct ordering gives no calibrated peak ratio. With two correlated lexical systems, consensus can also reward a shared error.

### 4. Adaptive fusion and query performance prediction

**9 · [Balasubramanian & Allan, Modeling Relative Effectiveness to Leverage Multiple Ranking Algorithms](https://ciir-publications.cs.umass.edu/getpdf.php?id=971)** · Full text, ReEff and selective fusion. ReEff regresses the effectiveness difference between rankers on aggregate score and retrieval features. The paper explicitly considers selecting a single ranking or fusing, choosing subsets and weighting inputs. On learning-to-rank data, selection improved roughly 5% of queries by more than 10% relative to a fixed ranker. This is a close precedent for the proposed decision itself. Transfer of a pair-level decision to an unseen collection with scarce judgments remains a separate question.

**10 · [Roitman, Enhanced Performance Prediction of Fusion-Based Retrieval (ICTIR 2018)](https://research.ibm.com/publications/enhanced-performance-prediction-of-fusion-based-retrieval)** · Publisher abstract. Reference-list predictors combine base-list quality estimates according to similarity to the fused list. Modeling relevance-dependent relationships improved prediction accuracy in the reported evaluation. This connects V5’s overlap and effectiveness features to query performance prediction. Predicting absolute fused quality can track query difficulty while missing which of two fusion rules wins. The abstract gives no basis for estimating ten-query selection gains.

**11 · [Hsu, Wang & Tzeng, DAT: Dynamic Alpha Tuning for Hybrid Retrieval (2025)](https://arxiv.org/abs/2503.23013)** · Preprint abstract. An LLM judges each retriever’s first result for the current query. Normalized judgments set the dense–BM25 mixture, with reported gains over fixed weights across metrics. Both DAT and P@1 weighting use evidence at rank one. DAT incurs inference cost and observes the current documents, whereas V5 uses a historical average shared by all queries. Their effectiveness and supervision costs cannot be equated.

### 5. Predicting failure, diversity and complementarity

**12 · [Ng & Kantor, Predicting the Effectiveness of Naive Data Fusion on the Basis of System Characteristics (2000)](https://www.researchgate.net/publication/220433460_Predicting_the_effectiveness_of_nave_data_fusion_on_the_basis_of_system_characteristics)** · [Indexed abstract](https://iris.sena.edu.co/EdsRecord/eric%2CEJ615319?sid=8324997) and author abstract. The study evaluates similarity in system effectiveness alongside dissimilarity of outputs for symmetric fusion, using ROC analysis to assess discrimination. This closely anticipates combining an absolute precision gap with list disagreement. The relevant extension is whether a top-rank gap adds predictive information beyond overall effectiveness and diversity for PN versus WRRF. No effect size is inferred from the abstract.

**13 · [Wu & McClean, Performance Prediction of Data Fusion for Information Retrieval (2006)](https://doi.org/10.1016/j.ipm.2005.08.004)** · [Full text](https://ccc.inaoep.mx/~villasen/bib/Performance%20prediction%20of%20data%20fusion%20for%20IR.pdf). Regression models link characteristics of groups of three to ten runs to CombSum and CombMNZ performance. Experiments on TREC 6, 2001 and 2004 reported useful predictive accuracy across differing conditions. This establishes prior art for predicting fusion performance from run properties. The response variable matters. A prediction of high fused MAP can coexist with a loss against the stronger component or another rule.

## What V5 actually supports

I recomputed the following unweighted means from the saved JSON, taking each of the 15 pairs on each of SciFact, NFCorpus and ArguAna once. These are test nDCG@10 values. The final column comes exclusively from the supplied assessment, which reports removing identical query/document IDs and replenishing the candidate lists before fusion.

| Method | Saved full tuning | Saved ten-query tuning | Reviewer ten-query tuning after ID filtering |
|---|---:|---:|---:|
| Tuned RRF | 0.42019 | 0.41617 | 0.45732 |
| PN | 0.42622 | 0.41816 | 0.45939 |
| Joint WRRF | 0.43619 | unavailable | 0.46909 |
| RRF-CC | 0.43667 | 0.42586 | 0.46886 |

The reviewer also reports 0.42594 for joint WRRF under the original ten-query protocol and 33 PN losses in 45 settings under each protocol. V5 computes joint WRRF matrices but omits that method from the saved ten-query summary. The additional draw results and ID-filtered runs were not independently reproduced here. The reviewer’s comparison uses 100 draws, which measure sensitivity to label selection on shared data.

**Reliability helps relative to a weak baseline.** In the saved full-tuning results all seven estimators raise mean PN by 0.0033–0.0045. The strongest mean, P@3-weighted PN at 0.43075, still trails joint WRRF by about 0.0054. The reviewer reports that filtering changes the leading estimator to P@1. Treat the estimator ordering as unstable. Ten labeled queries give a raw P@1 resolution of 0.1. One changed judgment can move the estimate by that entire step. V5’s smoothed value for zero successes would be 1/12, compared with a raw zero floored at one millionth for weighting. This illustrates how much the prior could matter. The saved reliability sweep used all tuning queries.

**A crossover is weak evidence of complementarity.** V5 checks the sign of the difference in mean cumulative relevant counts at depths 1, 3, 5, 10, 20, 50 and 100. The full-tuning PN minus RRF-CC mean was −0.00583 with a crossover (3 strict wins in 11) and −0.01194 otherwise (4 in 34). Only NFCorpus BM25 Short plus word TF-IDF and ArguAna word plus character TF-IDF showed both signs by depth 10. Neither was a strict PN win. A sign change can occur because A and B find the same relevant documents at different ranks. Conversely, two systems can find disjoint relevant documents at identical depths and never cross. Mean curves also hide which queries drive the difference. A late crossing can affect the fused top ten through agreement below rank ten, so its relevance depends on actual document overlap.

**Quality imbalance is plausible but confounded.** The reviewer reports Spearman correlations between the absolute tuning P@3 gap and full-tuning PN minus RRF-CC of −0.854, −0.179 and −0.829 respectively for SciFact, NFCorpus and ArguAna after filtering. The pooled −0.640 obscures NFCorpus. Both a large gap and a loss can arise repeatedly from one weak ranker paired with five others. RRF-CC can drop that ranker entirely. A gain from choosing a single system would say little about the preferred decay curve.

## What would distinguish a contribution

The following are criteria for evaluating a future claim. No new algorithm or experiment is part of this milestone.

1. **Define the decision unit.** For a collection and retriever pair, can ten labeled queries identify when relaxing equal peaks improves expected test nDCG@10? A query-specific decision requires different inputs and evidence. Report both the number of labeled queries and the document judgments available per query.
2. **Isolate the constraint.** Compare PN with free weights at the same offsets to measure the effect of peak freedom. Compare joint WRRF with RRF-CC to isolate extra decay freedom. PN versus joint WRRF changes both. Include the tuning-selected single retriever, fixed and tuned RRF, reliability-weighted PN and a tuned score mixture. Separate interior weights from endpoint wins. Report matched search budgets alongside full grids, tie rules and distinct induced rankings.
3. **Test incremental information.** Start with overall effectiveness difference and overlap as in Ng & Kantor. Assess whether early precision, uniquely relevant hits, rank-one disagreement and early crossover add held-out value. Measure regret as the test score of the best candidate in hindsight minus the chosen score. Compare with always choosing joint WRRF and with a fixed choice selected on development data. Keep hindsight choices out of training and deployment features.
4. **Protect the label budget and evaluation.** Compute every supervised statistic and choose parameters within the same draw. Fix any estimator choice on separate development data. Apply a documented self-match rule before truncation and replenish lists. Check metrics against an independent evaluator. Verify that zero-weight Z-score endpoints exactly reproduce the active list even for negative scores. The reviewer reports no change in selected full-tuning scores from that endpoint fix. The frozen code retains the issue.
5. **Require independent evidence.** Reserve unseen collections and retriever families, including neural sparse and dense systems. Freeze hypotheses and comparison rules before examining new test outcomes. Within a collection, resample queries jointly across all methods and pairs, repeating tuning when estimating label-sampling uncertainty. Report collection-specific effects and sensitivity to dropping each retriever. Query resampling alone cannot justify transfer to new collections. The three reused datasets, 45 overlapping settings and repeated draws cannot supply independent replications for that claim.

**Decision.** The evidence supports an exploratory report about limitations of equal peak voting. It does not establish algorithmic superiority, a reliable early-crossover effect, or novelty of adaptive selection. The narrower empirical contribution would require reproducible reductions in held-out regret beyond established quality and diversity predictors. A null result on that comparison would also answer the research question.
