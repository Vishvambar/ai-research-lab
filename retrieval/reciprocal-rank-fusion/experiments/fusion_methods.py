"""
Fusion methods and retrieval/diagnostic metrics for systematic RRF experiments.
"""

import numpy as np
from scipy.stats import kendalltau, spearmanr


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def average_precision(ranking, relevant_docs):
    if not relevant_docs:
        return 0.0
    hits = 0
    s = 0.0
    for rank, doc_id in enumerate(ranking, start=1):
        if doc_id in relevant_docs:
            hits += 1
            s += hits / rank
    return s / len(relevant_docs)


def mean_average_precision(rankings_by_query, ground_truth):
    if not rankings_by_query:
        return 0.0
    return float(np.mean([
        average_precision(r, ground_truth[q])
        for q, r in rankings_by_query.items()
    ]))


def ndcg_at_k(ranking, relevant_docs, k=10, gain="linear"):
    """
    TREC / BEIR nDCG@k supporting both:
      - binary relevance: `relevant_docs` is a set of doc_ids (gain = 1)
      - graded relevance: `relevant_docs` is a dict[doc_id -> int/float grade]
    `gain`:
      - "linear" (default): matches pytrec_eval / BEIR `ndcg_cut` (gain = rel)
      - "exp": exponential gain (gain = 2^rel - 1) for sensitivity analysis
    """
    if not relevant_docs or k <= 0:
        return 0.0
    is_graded = isinstance(relevant_docs, dict)

    def _gain(rel):
        return float(rel) if gain == "linear" else float(2.0 ** rel - 1.0)

    dcg = 0.0
    for rank, doc_id in enumerate(ranking[:k], start=1):
        if is_graded:
            rel = relevant_docs.get(doc_id, 0)
            if rel > 0:
                dcg += _gain(rel) / np.log2(rank + 1)
        elif doc_id in relevant_docs:
            dcg += 1.0 / np.log2(rank + 1)
    if is_graded:
        ideal_rels = sorted((v for v in relevant_docs.values() if v > 0), reverse=True)[:k]
        idcg = sum(_gain(rel) / np.log2(rank + 1) for rank, rel in enumerate(ideal_rels, start=1))
    else:
        ideal_hits = min(len(relevant_docs), k)
        idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return float(dcg / idcg) if idcg > 0 else 0.0


def precision_at_1(ranking, relevant_docs):
    if not ranking or not relevant_docs:
        return 0.0
    if isinstance(relevant_docs, dict):
        return 1.0 if relevant_docs.get(ranking[0], 0) > 0 else 0.0
    return 1.0 if ranking[0] in relevant_docs else 0.0


def rank_biased_overlap(r1, r2, p=0.9, max_depth=None):
    """Finite-depth extrapolated Rank-Biased Overlap (Webber et al., 2010)."""
    d = min(len(r1), len(r2))
    if max_depth is not None:
        d = min(d, max_depth)
    if d == 0:
        return 0.0
    s1, s2 = set(), set()
    overlap = 0
    total = 0.0
    for i in range(d):
        a, b = r1[i], r2[i]
        if a == b:
            overlap += 1
        else:
            if a in s2:
                overlap += 1
            if b in s1:
                overlap += 1
        s1.add(a)
        s2.add(b)
        agreement = overlap / (i + 1)
        total += (p ** i) * agreement
    return float((1.0 - p) * total)


def mrr_score(ranking, relevant_docs):
    for rank, doc_id in enumerate(ranking, start=1):
        if doc_id in relevant_docs:
            return 1.0 / rank
    return 0.0


def recall_at_k(ranking, relevant_docs, k=10):
    if not relevant_docs or k <= 0:
        return 0.0
    hits = sum(1 for doc_id in ranking[:k] if doc_id in relevant_docs)
    return hits / len(relevant_docs)


def jaccard_at_k(r1, r2, k=10):
    s1, s2 = set(r1[:k]), set(r2[:k])
    union = len(s1 | s2)
    return len(s1 & s2) / union if union > 0 else 1.0


def rank_corr(r1, r2, method="spearman"):
    pos1 = {d: i for i, d in enumerate(r1)}
    pos2 = {d: i for i, d in enumerate(r2)}
    common = [d for d in r1 if d in pos2]
    if len(common) < 3:
        return 0.0
    x = [pos1[d] for d in common]
    y = [pos2[d] for d in common]
    val = spearmanr(x, y).statistic if method == "spearman" else kendalltau(x, y).statistic
    return float(val) if not np.isnan(val) else 0.0


def pairwise_correlation_matrix(retriever_outputs, qids=None, top_c=None, method="spearman"):
    names = list(retriever_outputs.keys())
    M = len(names)
    if qids is None:
        qids = list(retriever_outputs[names[0]].keys())
    corr = np.eye(M, dtype=float)
    for i in range(M):
        for j in range(i + 1, M):
            vals = []
            for q in qids:
                r1 = [d for d, _ in retriever_outputs[names[i]][q]]
                r2 = [d for d, _ in retriever_outputs[names[j]][q]]
                if top_c is not None:
                    r1, r2 = r1[:top_c], r2[:top_c]
                    # Compute correlation on union using cutoff+1 for absent docs
                    union = list(dict.fromkeys(r1 + r2))
                    p1 = {d: idx for idx, d in enumerate(r1)}
                    p2 = {d: idx for idx, d in enumerate(r2)}
                    x = [p1.get(d, top_c) for d in union]
                    y = [p2.get(d, top_c) for d in union]
                    val = spearmanr(x, y).statistic if method == "spearman" else kendalltau(x, y).statistic
                    vals.append(float(val) if not np.isnan(val) else 0.0)
                else:
                    vals.append(rank_corr(r1, r2, method=method))
            mean_v = float(np.mean(vals))
            corr[i, j] = corr[j, i] = mean_v
    return names, corr


# ---------------------------------------------------------------------------
# Fusion Methods
# ---------------------------------------------------------------------------

def _sort_scores(scores):
    # Round to 12 decimals so mathematically equal scores (e.g. PN-AC-RRF with equal k_i
    # vs standard RRF) break ties identically despite floating-point representation noise.
    return [d for d, _ in sorted(scores.items(), key=lambda x: (-round(float(x[1]), 12), x[0]))]


def rrf_fuse(rankings, k=60, weights=None, cutoff=None, tail_impute=False):
    """
    Standard / Weighted / Tail-Imputed RRF.
    rankings: list of list[doc_id]
    weights:  optional list[float], defaults to all 1.0
    cutoff:   if set, only top `cutoff` docs from each ranking are observed
    tail_impute: if True and cutoff is set, missing docs get 1/(k + cutoff + 1)
                 instead of 0.
    """
    M = len(rankings)
    if weights is None:
        weights = [1.0] * M
    truncated = [r[:cutoff] if cutoff is not None else r for r in rankings]
    all_docs = set()
    pos_maps = []
    for r in truncated:
        all_docs.update(r)
        pos_maps.append({d: idx + 1 for idx, d in enumerate(r)})

    scores = {}
    for d in all_docs:
        total = 0.0
        for i in range(M):
            rank = pos_maps[i].get(d)
            if rank is not None:
                total += weights[i] / (k + rank)
            elif tail_impute and cutoff is not None:
                total += weights[i] / (k + cutoff + 1)
        scores[d] = total
    return _sort_scores(scores)


def asymmetric_curvature_rrf(rankings, ks, peak_normalized=True):
    """
    Each retriever r uses its own curvature constant k_r:
      unnormalized:    1 / (k_r + rank)
      peak_normalized: (k_r + 1) / (k_r + rank)   [rank=1 contributes 1.0 for every r]
    """
    scores = {}
    for r, k_r in zip(rankings, ks):
        scale = (k_r + 1.0) if peak_normalized else 1.0
        for rank, d in enumerate(r, start=1):
            scores[d] = scores.get(d, 0.0) + scale / (k_r + rank)
    return _sort_scores(scores)


def mass_normalized_ac_rrf(rankings, ks, cutoff=100):
    """
    Total-voting-mass-normalized AC-RRF (isolates mass allocation vs peak parity).
    Every retriever distributes exactly 1.0 total mass across its top-C ranks:
      V(k_r, C) = sum_{i=1}^C 1 / (k_r + i)
      contrib(d) = (1 / V(k_r, C)) * (1 / (k_r + rank_r(d)))
    """
    scores = {}
    for r, k_r in zip(rankings, ks):
        sub = r[:cutoff] if cutoff is not None else r
        c_eff = len(sub)
        if c_eff == 0:
            continue
        mass = sum(1.0 / (k_r + i) for i in range(1, c_eff + 1))
        for rank, d in enumerate(sub, start=1):
            scores[d] = scores.get(d, 0.0) + (1.0 / (mass * (k_r + rank)))
    return _sort_scores(scores)


def rrf_cc_fuse(rankings, weights, ks, cutoff=None):
    """
    Generalized Weighted Reciprocal Rank Fusion / RRF-CC (Bruch et al., TOIS 2023).
    For 2 retrievers with weights=(alpha, 1-alpha) and ks=(k1, k2):
      S(d) = alpha / (k1 + r1(d)) + (1 - alpha) / (k2 + r2(d))
    Note: PN-AC-RRF is the special case alpha = (k1 + 1) / (k1 + k2 + 2).
    """
    scores = {}
    for r, w_r, k_r in zip(rankings, weights, ks):
        sub = r[:cutoff] if cutoff is not None else r
        for rank, d in enumerate(sub, start=1):
            scores[d] = scores.get(d, 0.0) + w_r / (k_r + rank)
    return _sort_scores(scores)


def rrf_voting_mass(k, cutoff=20):
    """Cumulative peak-normalized voting mass V(k, C) = sum_{r=1}^C (k+1)/(k+r)."""
    return float(sum((k + 1.0) / (k + r) for r in range(1, cutoff + 1)))


def reliability_weighted_pn_rrf(rankings, ks, reliabilities, beta=1.0, cutoff=None):
    """
    Reliability-scaled PN-AC-RRF extension:
      S(d) = sum_r (q_r ** beta) * (k_r + 1) / (k_r + rank_r(d))
    When beta=0 (and q_r > 0), reduces to exact PN-AC-RRF.
    When beta=1, rank-1 voting power scales linearly with estimated reliability q_r.
    """
    scores = {}
    for r, k_r, q_r in zip(rankings, ks, reliabilities):
        sub = r[:cutoff] if cutoff is not None else r
        amp = (max(float(q_r), 1e-6) ** beta) * (k_r + 1.0)
        for rank, d in enumerate(sub, start=1):
            scores[d] = scores.get(d, 0.0) + amp / (k_r + rank)
    return _sort_scores(scores)


def agreement_adaptive_rrf(rankings, k_low=5, k_high=80, method="spearman"):
    """
    Adjusts global k(q) from average pairwise agreement between the input rankings.
    High agreement -> k_low (sharpen top ranks).
    Low agreement  -> k_high (enforce consensus).
    """
    M = len(rankings)
    if M < 2:
        return rrf_fuse(rankings, k=60)
    corrs = []
    for i in range(M):
        for j in range(i + 1, M):
            corrs.append(rank_corr(rankings[i], rankings[j], method=method))
    mean_corr = float(np.clip(np.mean(corrs), 0.0, 1.0))
    k_q = k_high - mean_corr * (k_high - k_low)
    return rrf_fuse(rankings, k=k_q)


def inverse_redundancy_weights(corr_matrix, gamma=1.0, floor=0.0):
    """
    Unsupervised (label-free) decorrelation weights:
      redundancy_i = sum_{j != i} max(floor, corr[i, j])
      w_i = 1 / (1 + redundancy_i) ** gamma
    When 2 retrievers are near-identical (corr ~ 1.0) and 1 is orthogonal (corr ~ 0),
    the redundant pair gets ~0.5 weight each while the orthogonal one gets 1.0!
    """
    M = corr_matrix.shape[0]
    w = np.zeros(M, dtype=float)
    for i in range(M):
        red = sum(max(floor, float(corr_matrix[i, j])) for j in range(M) if j != i)
        w[i] = 1.0 / ((1.0 + red) ** gamma)
    return w


def decorrelated_rrf(rankings, k=60, corr_matrix=None, gamma=1.0, top_c=None):
    """
    If corr_matrix is provided, uses global corpus-level unsupervised weights.
    Otherwise computes per-query pairwise rank correlation on the fly.
    """
    M = len(rankings)
    if corr_matrix is None:
        corr = np.eye(M, dtype=float)
        for i in range(M):
            for j in range(i + 1, M):
                r1 = rankings[i][:top_c] if top_c else rankings[i]
                r2 = rankings[j][:top_c] if top_c else rankings[j]
                if top_c:
                    union = list(dict.fromkeys(r1 + r2))
                    p1 = {d: idx for idx, d in enumerate(r1)}
                    p2 = {d: idx for idx, d in enumerate(r2)}
                    x = [p1.get(d, top_c) for d in union]
                    y = [p2.get(d, top_c) for d in union]
                    val = spearmanr(x, y).statistic
                    v = float(val) if not np.isnan(val) else 0.0
                else:
                    v = rank_corr(r1, r2, method="spearman")
                corr[i, j] = corr[j, i] = v
    else:
        corr = corr_matrix
    weights = inverse_redundancy_weights(corr, gamma=gamma)
    return rrf_fuse(rankings, k=k, weights=weights, cutoff=top_c)


def score_fuse_minmax(scored_rankings, weights=None):
    M = len(scored_rankings)
    if weights is None:
        weights = [1.0] * M
    scores = {}
    for w, sr in zip(weights, scored_rankings):
        vals = np.array([s for _, s in sr], dtype=float)
        mn, mx = vals.min(), vals.max()
        span = (mx - mn) if mx > mn else 1.0
        for d, s in sr:
            scores[d] = scores.get(d, 0.0) + w * ((s - mn) / span)
    return _sort_scores(scores)


def score_fuse_zscore(scored_rankings, weights=None):
    """
    Z-score CombSUM. Skips any retriever with weight == 0 so excluded retrievers
    cannot insert zero-scored documents that outrank negative z-scores.
    For active retrievers, missing documents default to score 0.0 (the retriever mean).
    """
    M = len(scored_rankings)
    if weights is None:
        weights = [1.0] * M
    scores = {}
    for w, sr in zip(weights, scored_rankings):
        if w == 0.0 or not sr:
            continue
        vals = np.array([s for _, s in sr], dtype=float)
        mu, sd = vals.mean(), vals.std()
        sd = sd if sd > 1e-12 else 1.0
        for d, s in sr:
            scores[d] = scores.get(d, 0.0) + w * ((s - mu) / sd)
    return _sort_scores(scores)


def score_fuse_dbsf(scored_rankings, weights=None):
    """Distribution-Based Score Fusion: clip to [mu - 3*sd, mu + 3*sd] then normalize to [0, 1]."""
    M = len(scored_rankings)
    if weights is None:
        weights = [1.0] * M
    scores = {}
    for w, sr in zip(weights, scored_rankings):
        vals = np.array([s for _, s in sr], dtype=float)
        mu, sd = vals.mean(), vals.std()
        lo, hi = mu - 3.0 * sd, mu + 3.0 * sd
        span = (hi - lo) if hi > lo else 1.0
        for d, s in sr:
            norm_s = float(np.clip((s - lo) / span, 0.0, 1.0))
            scores[d] = scores.get(d, 0.0) + w * norm_s
    return _sort_scores(scores)


def comb_mnz(scored_rankings, cutoff=20):
    scores = {}
    counts = {}
    for sr in scored_rankings:
        sub = sr[:cutoff]
        vals = np.array([s for _, s in sub], dtype=float)
        mn, mx = vals.min(), vals.max()
        span = (mx - mn) if mx > mn else 1.0
        for d, s in sub:
            scores[d] = scores.get(d, 0.0) + ((s - mn) / span)
            counts[d] = counts.get(d, 0) + 1
    out = {d: scores[d] * counts[d] for d in scores}
    return _sort_scores(out)


def borda_count(rankings, weights=None):
    M = len(rankings)
    if weights is None:
        weights = [1.0] * M
    scores = {}
    for w, r in zip(weights, rankings):
        n = len(r)
        for idx, d in enumerate(r):
            scores[d] = scores.get(d, 0.0) + w * (n - idx)
    return _sort_scores(scores)


def paired_bootstrap_pvalue(scores_a, scores_b, n_boot=10000, seed=42):
    """
    Two-sided paired bootstrap p-value (with Phipson-Smyth +1 finite-sample floor)
    and 95% CI for mean(a - b).
    """
    rng = np.random.default_rng(seed)
    diff = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    obs = float(diff.mean())
    n = len(diff)
    if n == 0:
        return 0.0, 0.0, 0.0, 1.0
    # Chunk to avoid large peak memory on 10k x 1500
    boot_means = np.empty(n_boot, dtype=float)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        end = min(start + chunk, n_boot)
        idx = rng.integers(0, n, size=(end - start, n))
        boot_means[start:end] = diff[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    c_le = int(np.sum(boot_means <= 0.0))
    c_ge = int(np.sum(boot_means >= 0.0))
    p_two = float(2.0 * (min(c_le, c_ge) + 1) / (n_boot + 1))
    return obs, ci_lo, ci_hi, min(1.0, p_two)


def holm_bonferroni(pvals):
    """Holm-Bonferroni step-down adjusted p-values preserving input order."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * float(pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj.tolist()

