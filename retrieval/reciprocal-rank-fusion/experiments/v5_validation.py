"""
V5 Validation Suite (fast vectorized engine, mathematically identical to fusion_methods.py):
  1. Unit tests verifying ALL 3 V4->V5 bug fixes:
       - pytrec_eval linear nDCG@10 (0.5000 vs 0.3333 exp)
       - Z-Score CombSUM zero-weight endpoint invariance
       - Equal-k PN-AC-RRF vs Standard RRF ranking equivalence
       - Exact deduplicated RRF-CC grid count (155 unique configs, strictly containing all 25 PN)
  2. All-Pairs (6 choose 2 = 15) study across 3 real BEIR datasets
     (SciFact, NFCorpus, ArguAna) = 45 real retrieval settings.
  3. Cross-setting meta-analysis of the Cumulative Relevance Crossover Hypothesis.
  4. Systematic comparison of 7 train-estimated reliability estimators for
     Reliability-Weighted PN-AC-RRF across all 45 retrieval settings.
"""

import json
import os
import time
import numpy as np
from scipy.stats import spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from beir_loader import compute_beir_retrievers, load_beir_dataset, load_beir_tune_eval_splits
from fusion_methods import (
    asymmetric_curvature_rrf,
    jaccard_at_k,
    mrr_score,
    ndcg_at_k,
    precision_at_1,
    rank_biased_overlap,
    rrf_fuse,
    score_fuse_zscore,
)

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

RETRIEVER_NAMES = ["bm25", "bm25_short", "tfidf_word", "tfidf_bigram", "tfidf_char", "lsa_semantic"]
K_GRID = [1, 5, 10, 20, 60]
ALPHA_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
ALPHA_CC_BASE = [0.0, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0]
DEPTHS = [1, 3, 5, 10, 20, 50, 100]
LOG_DISCOUNTS = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))  # ranks 1..10


def build_dedup_rrf_cc_grid():
    seen = set()
    configs = []

    def _add(alpha, k1, k2):
        if alpha == 0.0:
            key = (0.0, None, k2)
        elif alpha == 1.0:
            key = (1.0, k1, None)
        else:
            key = (round(alpha, 12), k1, k2)
        if key not in seen:
            seen.add(key)
            configs.append((float(alpha), k1, k2))

    for al in ALPHA_CC_BASE:
        for k1 in K_GRID:
            for k2 in K_GRID:
                _add(al, k1, k2)
    for k1 in K_GRID:
        for k2 in K_GRID:
            _add((k1 + 1.0) / (k1 + k2 + 2.0), k1, k2)
    return configs


DEDUP_CC_GRID = build_dedup_rrf_cc_grid()


def run_unit_tests():
    gt = {"A": 2, "B": 1}
    assert abs(ndcg_at_k(["B", "A"], gt, 1, "linear") - 0.5) < 1e-9
    assert abs(ndcg_at_k(["B", "A"], gt, 1, "exp") - 1.0 / 3.0) < 1e-9

    r1 = [("a", 10.0), ("b", 2.0), ("c", 1.0)]
    r2 = [("x", 50.0), ("y", 40.0), ("z", 10.0)]
    assert score_fuse_zscore([r1, r2], weights=[1.0, 0.0]) == ["a", "b", "c"]
    assert score_fuse_zscore([r1, r2], weights=[0.0, 1.0]) == ["x", "y", "z"]

    l1 = ["d1", "d2", "d3", "d4", "d5", "d6"]
    l2 = ["d4", "d2", "d6", "d1", "d5", "d3"]
    for k in K_GRID:
        assert rrf_fuse([l1, l2], k=k) == asymmetric_curvature_rrf([l1, l2], [k, k], peak_normalized=True)

    assert len(DEDUP_CC_GRID) == 155
    for k1 in K_GRID:
        for k2 in K_GRID:
            al_pn = round((k1 + 1.0) / (k1 + k2 + 2.0), 12)
            assert any(round(a, 12) == al_pn and x == k1 and y == k2 for a, x, y in DEDUP_CC_GRID)
    print(f"[PASS] All 4 unit tests passed (linear nDCG, Z-Score zero-weight, equal-k PN==RRF, dedup RRF-CC={len(DEDUP_CC_GRID)})")


def _encode_pair_queries(qids, s1_dict, s2_dict, qrels, top_c=100):
    """
    Encodes each query's candidate union as compact numpy arrays sorted by doc_id
    so tie-breaking by ascending index matches ascending doc_id exactly!
    """
    encoded = []
    for q in qids:
        l1 = s1_dict[q][:top_c]
        l2 = s2_dict[q][:top_c]
        union = sorted(set(d for d, _ in l1) | set(d for d, _ in l2))
        idx_map = {d: i for i, d in enumerate(union)}
        n = len(union)
        r1 = np.zeros(n, dtype=np.int32)
        r2 = np.zeros(n, dtype=np.int32)
        z1 = np.zeros(n, dtype=np.float64)
        z2 = np.zeros(n, dtype=np.float64)

        v1 = np.array([s for _, s in l1], dtype=np.float64)
        sd1 = v1.std(); sd1 = sd1 if sd1 > 1e-12 else 1.0
        mu1 = v1.mean()
        for rank, (d, s) in enumerate(l1, start=1):
            ix = idx_map[d]
            r1[ix] = rank
            z1[ix] = (s - mu1) / sd1

        v2 = np.array([s for _, s in l2], dtype=np.float64)
        sd2 = v2.std(); sd2 = sd2 if sd2 > 1e-12 else 1.0
        mu2 = v2.mean()
        for rank, (d, s) in enumerate(l2, start=1):
            ix = idx_map[d]
            r2[ix] = rank
            z2[ix] = (s - mu2) / sd2

        rel = qrels[q]
        gains = np.zeros(n, dtype=np.float64)
        if isinstance(rel, dict):
            for i, d in enumerate(union):
                g = rel.get(d, 0)
                if g > 0:
                    gains[i] = float(g)
            ideal = np.sort([v for v in rel.values() if v > 0])[::-1][:10]
        else:
            for i, d in enumerate(union):
                if d in rel:
                    gains[i] = 1.0
            ideal = np.ones(min(len(rel), 10), dtype=np.float64)
        idcg = float(np.sum(ideal * LOG_DISCOUNTS[:len(ideal)]))
        encoded.append((r1, r2, z1, z2, gains, idcg, len(l1), len(l2)))
    return encoded


def _batch_ndcg10(encoded, score_fn_batch):
    """
    `score_fn_batch(r1, r2, z1, z2, c1, c2)` returns shape (n_configs, n_docs).
    Uses argpartition + stable sort with rounded scores so tie-breaking matches doc_id.
    """
    n_q = len(encoded)
    # Infer n_configs from first query
    first = score_fn_batch(*encoded[0][:4], encoded[0][6], encoded[0][7])
    n_cfg = first.shape[0]
    out = np.zeros((n_cfg, n_q), dtype=np.float32)

    for qi, (r1, r2, z1, z2, gains, idcg, c1, c2) in enumerate(encoded):
        if idcg <= 0.0:
            continue
        scores = first if qi == 0 else score_fn_batch(r1, r2, z1, z2, c1, c2)
        k_eff = min(10, scores.shape[1])
        # Vectorized top-10 via rounded descending sort (union is typically ~150 docs)
        order = np.argsort(-np.round(scores, 12), axis=1, kind="stable")[:, :k_eff]
        dcg = (gains[order] * LOG_DISCOUNTS[:k_eff]).sum(axis=1)
        out[:, qi] = (dcg / idcg).astype(np.float32)
    return out


def _cum_rel_curve(qids, ranking_dict, qrels, depths=DEPTHS):
    out = np.zeros(len(depths), dtype=float)
    for q in qids:
        rel = qrels[q]
        r = ranking_dict[q]
        is_dict = isinstance(rel, dict)
        cum = 0
        d_ptr = 0
        for rank_idx, doc_id in enumerate(r, start=1):
            if (rel.get(doc_id, 0) > 0) if is_dict else (doc_id in rel):
                cum += 1
            while d_ptr < len(depths) and rank_idx == depths[d_ptr]:
                out[d_ptr] += cum
                d_ptr += 1
        while d_ptr < len(depths):
            out[d_ptr] += cum
            d_ptr += 1
    return out / len(qids)


def _compute_reliability(estimator, qids, r_list, qrels):
    vals = []
    for q in qids:
        r = r_list[q]
        rel = qrels[q]
        is_dict = isinstance(rel, dict)

        def _hit(d):
            return (rel.get(d, 0) > 0) if is_dict else (d in rel)

        if estimator in ("p1", "smooth_p1"):
            vals.append(1.0 if (r and _hit(r[0])) else 0.0)
        elif estimator == "p3":
            vals.append(sum(1 for d in r[:3] if _hit(d)) / 3.0)
        elif estimator == "p5":
            vals.append(sum(1 for d in r[:5] if _hit(d)) / 5.0)
        elif estimator == "mrr":
            vals.append(mrr_score(r, rel))
        elif estimator == "ndcg10":
            vals.append(ndcg_at_k(r, rel, 10, "linear"))
        elif estimator == "auc_g":
            vals.append(float(np.mean([sum(1 for d in r[:dd] if _hit(d)) for dd in (1, 3, 5, 10, 20)])))
    if estimator == "smooth_p1":
        return float((sum(vals) + 1.0) / (len(vals) + 2.0))
    return float(np.mean(vals))


def _eval_expected_tie(tr_mat, te_mat, idx):
    tm = tr_mat[:, idx].mean(axis=1)
    tied = np.where(np.isclose(tm, tm.max(), atol=1e-7))[0]
    return float(te_mat[tied].mean())


def _crossover_stats(g1, g2):
    diff = g1 - g2
    has_cross = bool(np.any(diff > 1e-6) and np.any(diff < -1e-6))
    strength = float(min(diff.max(), -diff.min())) if has_cross else 0.0
    cross_depth = None
    if has_cross:
        for i in range(len(diff) - 1):
            if diff[i] * diff[i + 1] < 0:
                cross_depth = f"{DEPTHS[i]}-{DEPTHS[i+1]}"
                break
    return has_cross, strength, cross_depth, diff.tolist()


def _load_dataset_with_splits(ds_name):
    ds_dir = os.path.join(DATA_DIR, ds_name)
    if ds_name == "scifact":
        return load_beir_tune_eval_splits(ds_dir, "train", "test")
    if ds_name == "nfcorpus":
        return load_beir_tune_eval_splits(ds_dir, "dev", "test")
    if ds_name == "arguana":
        corpus, q_all, qr_all = load_beir_dataset(ds_dir, "test")
        qids = sorted(q_all.keys())
        perm = np.random.default_rng(42).permutation(len(qids))
        mid = len(qids) // 2
        tr_ids = [qids[i] for i in perm[:mid]]
        te_ids = [qids[i] for i in perm[mid:]]
        return (
            corpus,
            {q: q_all[q] for q in tr_ids}, {q: qr_all[q] for q in tr_ids},
            {q: q_all[q] for q in te_ids}, {q: qr_all[q] for q in te_ids},
            0,
        )
    raise ValueError(ds_name)


def run_dataset(ds_name, n_reps_low=100, seed=42, top_c=100):
    t0 = time.time()
    corpus, tune_q, tune_qr, test_q, test_qr, excl = _load_dataset_with_splits(ds_name)
    print(f"\n================ V5 {ds_name.upper()} (docs={len(corpus)}, tune={len(tune_q)}, excl={excl}, test={len(test_q)}) ================")
    all_q = {**test_q, **tune_q}
    outs = compute_beir_retrievers(corpus, all_q, top_c=top_c, lsa_dim=128, seed=seed)

    tune_qids = sorted(tune_q.keys())
    test_qids = sorted(test_q.keys())
    lists_tr = {nm: {q: [d for d, _ in outs[nm][q][:top_c]] for q in tune_qids} for nm in RETRIEVER_NAMES}
    lists_te = {nm: {q: [d for d, _ in outs[nm][q][:top_c]] for q in test_qids} for nm in RETRIEVER_NAMES}

    indiv = {}
    g_tune = {}
    estimators = ["p1", "smooth_p1", "p3", "p5", "mrr", "ndcg10", "auc_g"]
    rel_cache = {nm: {e: _compute_reliability(e, tune_qids, lists_tr[nm], tune_qr) for e in estimators} for nm in RETRIEVER_NAMES}

    for nm in RETRIEVER_NAMES:
        nd = float(np.mean([ndcg_at_k(lists_te[nm][q], test_qr[q], 10, "linear") for q in test_qids]))
        p1 = float(np.mean([precision_at_1(lists_te[nm][q], test_qr[q]) for q in test_qids]))
        g_tune[nm] = _cum_rel_curve(tune_qids, lists_tr[nm], tune_qr)
        indiv[nm] = {"test_ndcg10": nd, "test_p1": p1, "tune_p1": rel_cache[nm]["p1"], "tune_G": g_tune[nm].tolist()}
        print(f"  {nm:<14}: test nDCG@10={nd:.4f} | test P@1={p1*100:.2f}% | tune G(1,5,10,20)=({g_tune[nm][0]:.2f},{g_tune[nm][2]:.2f},{g_tune[nm][3]:.2f},{g_tune[nm][4]:.2f})")

    # Pre-build mass normalization lookup table
    mass_tbl = {k: {c: float(sum(1.0 / (k + i) for i in range(1, c + 1))) for c in (top_c,)} for k in K_GRID}
    for k in K_GRID:
        mass_tbl[k][0] = 1.0

    # Precompute parameter arrays for vectorized scoring
    k_arr = np.array(K_GRID, dtype=np.float64)[:, None]
    al_arr = np.array(ALPHA_GRID, dtype=np.float64)[:, None]
    jk_a = np.array([a for a in ALPHA_GRID for _ in K_GRID], dtype=np.float64)[:, None]
    jk_k = np.array([k for _ in ALPHA_GRID for k in K_GRID], dtype=np.float64)[:, None]
    pk_1 = np.array([k1 for k1 in K_GRID for _ in K_GRID], dtype=np.float64)[:, None]
    pk_2 = np.array([k2 for _ in K_GRID for k2 in K_GRID], dtype=np.float64)[:, None]
    cc_a = np.array([a for a, _, _ in DEDUP_CC_GRID], dtype=np.float64)[:, None]
    cc_k1 = np.array([k1 for _, k1, _ in DEDUP_CC_GRID], dtype=np.float64)[:, None]
    cc_k2 = np.array([k2 for _, _, k2 in DEDUP_CC_GRID], dtype=np.float64)[:, None]

    def _score_std60(r1, r2, z1, z2, c1, c2):
        m1 = (r1 > 0); m2 = (r2 > 0)
        return (m1 * (1.0 / (60.0 + r1)) + m2 * (1.0 / (60.0 + r2)))[None, :]

    def _score_tuned_k(r1, r2, z1, z2, c1, c2):
        m1 = (r1 > 0); m2 = (r2 > 0)
        return np.where(m1, 1.0 / (k_arr + r1), 0.0) + np.where(m2, 1.0 / (k_arr + r2), 0.0)

    def _score_joint_wrrf(r1, r2, z1, z2, c1, c2):
        m1 = (r1 > 0); m2 = (r2 > 0)
        return np.where(m1, jk_a / (jk_k + r1), 0.0) + np.where(m2, (1.0 - jk_a) / (jk_k + r2), 0.0)

    def _score_pn(r1, r2, z1, z2, c1, c2):
        m1 = (r1 > 0); m2 = (r2 > 0)
        return np.where(m1, (pk_1 + 1.0) / (pk_1 + r1), 0.0) + np.where(m2, (pk_2 + 1.0) / (pk_2 + r2), 0.0)

    def _score_mass_norm(r1, r2, z1, z2, c1, c2):
        m1 = (r1 > 0); m2 = (r2 > 0)
        v1 = np.array([sum(1.0 / (k + i) for i in range(1, max(1, c1) + 1)) for k in pk_1[:, 0]])[:, None]
        v2 = np.array([sum(1.0 / (k + i) for i in range(1, max(1, c2) + 1)) for k in pk_2[:, 0]])[:, None]
        return np.where(m1, 1.0 / (v1 * (pk_1 + r1)), 0.0) + np.where(m2, 1.0 / (v2 * (pk_2 + r2)), 0.0)

    def _score_rrf_cc(r1, r2, z1, z2, c1, c2):
        m1 = (r1 > 0); m2 = (r2 > 0)
        return np.where(m1, cc_a / (cc_k1 + r1), 0.0) + np.where(m2, (1.0 - cc_a) / (cc_k2 + r2), 0.0)

    def _score_zscore(r1, r2, z1, z2, c1, c2):
        # Strictly skips zero-weight retriever via exact masking
        return al_arr * z1 + (1.0 - al_arr) * z2

    rng = np.random.default_rng(seed)
    draws_10 = [rng.choice(len(tune_qids), size=10, replace=False) for _ in range(n_reps_low)]
    full_idx = np.arange(len(tune_qids))

    pair_results = []
    print(f"\n  {'Pair':<26} {'cross?':>6} {'str':>6} {'dP@1':>6} {'Std60':>7} {'TunK':>7} {'PN':>7} {'CC155':>7} {'PN-TK':>7} {'PN-CC':>7} {'n10:PN-CC':>10}")
    for i in range(len(RETRIEVER_NAMES)):
        for j in range(i + 1, len(RETRIEVER_NAMES)):
            r1_nm, r2_nm = RETRIEVER_NAMES[i], RETRIEVER_NAMES[j]
            has_cross, c_str, c_depth, g_diff = _crossover_stats(g_tune[r1_nm], g_tune[r2_nm])
            dp1_tr = abs(indiv[r1_nm]["tune_p1"] - indiv[r2_nm]["tune_p1"])
            j10 = float(np.mean([jaccard_at_k(lists_tr[r1_nm][q], lists_tr[r2_nm][q], 10) for q in tune_qids]))
            rbo = float(np.mean([rank_biased_overlap(lists_tr[r1_nm][q], lists_tr[r2_nm][q], 0.9, top_c) for q in tune_qids]))

            enc_tr = _encode_pair_queries(tune_qids, outs[r1_nm], outs[r2_nm], tune_qr, top_c)
            enc_te = _encode_pair_queries(test_qids, outs[r1_nm], outs[r2_nm], test_qr, top_c)

            tr_m = {
                "std60": _batch_ndcg10(enc_tr, _score_std60),
                "tuned_k": _batch_ndcg10(enc_tr, _score_tuned_k),
                "joint_wrrf": _batch_ndcg10(enc_tr, _score_joint_wrrf),
                "mass_norm": _batch_ndcg10(enc_tr, _score_mass_norm),
                "pn": _batch_ndcg10(enc_tr, _score_pn),
                "rrf_cc": _batch_ndcg10(enc_tr, _score_rrf_cc),
                "zscore": _batch_ndcg10(enc_tr, _score_zscore),
            }
            te_m = {
                "std60": _batch_ndcg10(enc_te, _score_std60),
                "tuned_k": _batch_ndcg10(enc_te, _score_tuned_k),
                "joint_wrrf": _batch_ndcg10(enc_te, _score_joint_wrrf),
                "mass_norm": _batch_ndcg10(enc_te, _score_mass_norm),
                "pn": _batch_ndcg10(enc_te, _score_pn),
                "rrf_cc": _batch_ndcg10(enc_te, _score_rrf_cc),
                "zscore": _batch_ndcg10(enc_te, _score_zscore),
            }

            full = {k: _eval_expected_tie(tr_m[k], te_m[k], full_idx) for k in tr_m}
            n10_pn = float(np.mean([_eval_expected_tie(tr_m["pn"], te_m["pn"], idx) for idx in draws_10]))
            n10_tk = float(np.mean([_eval_expected_tie(tr_m["tuned_k"], te_m["tuned_k"], idx) for idx in draws_10]))
            n10_cc = float(np.mean([_eval_expected_tie(tr_m["rrf_cc"], te_m["rrf_cc"], idx) for idx in draws_10]))

            # Oracle gain & eff corr on tune split
            n_a_tr = np.array([ndcg_at_k(lists_tr[r1_nm][q], tune_qr[q], 10, "linear") for q in tune_qids])
            n_b_tr = np.array([ndcg_at_k(lists_tr[r2_nm][q], tune_qr[q], 10, "linear") for q in tune_qids])
            eff_corr = float(np.corrcoef(n_a_tr, n_b_tr)[0, 1]) if n_a_tr.std() > 0 and n_b_tr.std() > 0 else 0.0
            oracle_gain_tr = float(np.maximum(n_a_tr, n_b_tr).mean() - max(n_a_tr.mean(), n_b_tr.mean()))

            # Fast vectorized Reliability-Weighted PN sweep (beta=1.0, ALL 7 estimators, FULL tune split!)
            rel_scores = {}
            for est in estimators:
                q1 = max(rel_cache[r1_nm][est], 1e-6)
                q2 = max(rel_cache[r2_nm][est], 1e-6)

                def _score_rel(r1, r2, z1, z2, c1, c2, a1=q1, a2=q2):
                    m1 = (r1 > 0); m2 = (r2 > 0)
                    return np.where(m1, a1 * (pk_1 + 1.0) / (pk_1 + r1), 0.0) + np.where(m2, a2 * (pk_2 + 1.0) / (pk_2 + r2), 0.0)

                rt = _batch_ndcg10(enc_tr, _score_rel)
                re_ = _batch_ndcg10(enc_te, _score_rel)
                rel_scores[est] = _eval_expected_tie(rt, re_, full_idx)

            label = f"{r1_nm}+{r2_nm}"
            print(f"  {label:<26} {str(has_cross):>6} {c_str:>6.3f} {dp1_tr:>6.3f} {full['std60']:>7.4f} {full['tuned_k']:>7.4f} {full['pn']:>7.4f} {full['rrf_cc']:>7.4f} {full['pn']-full['tuned_k']:>+7.4f} {full['pn']-full['rrf_cc']:>+7.4f} {n10_pn-n10_cc:>+10.4f}")

            pair_results.append({
                "dataset": ds_name,
                "pair": label,
                "r1": r1_nm,
                "r2": r2_nm,
                "has_crossover_tune": has_cross,
                "crossover_strength_tune": c_str,
                "crossover_depth_tune": c_depth,
                "g_diff_tune": g_diff,
                "delta_p1_tune": dp1_tr,
                "jaccard10_tune": j10,
                "rbo09_tune": rbo,
                "eff_corr_tune": eff_corr,
                "oracle_gain_tune": oracle_gain_tr,
                "full_tune": full,
                "n10": {"pn": n10_pn, "tuned_k": n10_tk, "rrf_cc": n10_cc},
                "reliability_beta1": rel_scores,
            })

    print(f"  (V5 {ds_name} elapsed: {time.time() - t0:.1f}s)")
    return {"indiv": indiv, "pairs": pair_results}


def meta_analysis(all_pairs):
    print("\n================ V5 META-ANALYSIS (45 real retrieval settings) ================")
    dp1 = np.array([p["delta_p1_tune"] for p in all_pairs])
    cstr = np.array([p["crossover_strength_tune"] for p in all_pairs])
    cross_flag = np.array([p["has_crossover_tune"] for p in all_pairs])
    og = np.array([p["oracle_gain_tune"] for p in all_pairs])

    pn_vs_std = np.array([p["full_tune"]["pn"] - p["full_tune"]["std60"] for p in all_pairs])
    pn_vs_tk = np.array([p["full_tune"]["pn"] - p["full_tune"]["tuned_k"] for p in all_pairs])
    pn_vs_cc = np.array([p["full_tune"]["pn"] - p["full_tune"]["rrf_cc"] for p in all_pairs])
    n10_pn_vs_cc = np.array([p["n10"]["pn"] - p["n10"]["rrf_cc"] for p in all_pairs])
    n10_pn_vs_tk = np.array([p["n10"]["pn"] - p["n10"]["tuned_k"] for p in all_pairs])

    print(f"  Crossover pairs: {cross_flag.sum()}/{len(cross_flag)} | Non-crossover: {(~cross_flag).sum()}/{len(cross_flag)}")
    if cross_flag.sum() > 0 and (~cross_flag).sum() > 0:
        print(f"  Mean (PN - TunedK):   crossover={pn_vs_tk[cross_flag].mean():+.4f} vs non-cross={pn_vs_tk[~cross_flag].mean():+.4f}")
        print(f"  Mean (PN - RRF-CC):   crossover={pn_vs_cc[cross_flag].mean():+.4f} vs non-cross={pn_vs_cc[~cross_flag].mean():+.4f}")
    print(f"  Low-sup n=10 PN-CC:   mean={n10_pn_vs_cc.mean():+.4f} | wins={(n10_pn_vs_cc > 0).sum()}/{len(n10_pn_vs_cc)}")
    print(f"  Low-sup n=10 PN-Tunk: mean={n10_pn_vs_tk.mean():+.4f} | wins={(n10_pn_vs_tk > 0).sum()}/{len(n10_pn_vs_tk)}")

    r_dp1_cc = spearmanr(dp1, pn_vs_cc)
    r_dp1_tk = spearmanr(dp1, pn_vs_tk)
    r_cs_tk = spearmanr(cstr, pn_vs_tk)
    r_og_std = spearmanr(og, pn_vs_std)
    print("\n  Spearman correlations (descriptive; 45 settings share datasets/retrievers):")
    print(f"    |ΔP@1|(tune)      vs (PN - RRF-CC)(test): rho={r_dp1_cc.statistic:+.3f} (p={r_dp1_cc.pvalue:.4f})")
    print(f"    |ΔP@1|(tune)      vs (PN - TunedK)(test): rho={r_dp1_tk.statistic:+.3f} (p={r_dp1_tk.pvalue:.4f})")
    print(f"    crossover_str(tr) vs (PN - TunedK)(test): rho={r_cs_tk.statistic:+.3f} (p={r_cs_tk.pvalue:.4f})")
    print(f"    oracle_gain(tr)   vs (PN - Std60)(test) : rho={r_og_std.statistic:+.3f} (p={r_og_std.pvalue:.4f})")

    # Per-dataset summary
    print("\n  Per-dataset mean (PN - RRF-CC) & (PN - TunedK):")
    for ds in ("scifact", "nfcorpus", "arguana"):
        sub = [p for p in all_pairs if p["dataset"] == ds]
        print(f"    {ds:<10}: full PN-CC={np.mean([p['full_tune']['pn']-p['full_tune']['rrf_cc'] for p in sub]):+.4f} | full PN-TK={np.mean([p['full_tune']['pn']-p['full_tune']['tuned_k'] for p in sub]):+.4f} | n10 PN-CC={np.mean([p['n10']['pn']-p['n10']['rrf_cc'] for p in sub]):+.4f}")

    # Reliability estimator comparison across all 45 settings
    print("\n  Reliability-Weighted PN (β=1.0, train-estimated q_r) vs Plain PN across 45 settings:")
    plain = np.array([p["full_tune"]["pn"] for p in all_pairs])
    print(f"    {'Estimator':<12} {'Mean nDCG@10':>13} {'Mean Δ vs PN':>13} {'Worst Δ':>9} {'Wins/45':>8}")
    est_summary = {}
    for est in ["p1", "smooth_p1", "p3", "p5", "mrr", "ndcg10", "auc_g"]:
        vals = np.array([p["reliability_beta1"][est] for p in all_pairs])
        d = vals - plain
        wins = int(np.sum(d > 1e-6))
        print(f"    {est:<12} {vals.mean():>13.4f} {d.mean():>+13.4f} {d.min():>+9.4f} {wins:>5}/45")
        est_summary[est] = {"mean": float(vals.mean()), "mean_diff": float(d.mean()), "worst_diff": float(d.min()), "wins": wins}

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7))
    colors = {"scifact": "#d62728", "nfcorpus": "#1f77b4", "arguana": "#2ca02c"}
    for ds in ("scifact", "nfcorpus", "arguana"):
        sub = [p for p in all_pairs if p["dataset"] == ds]
        axes[0].scatter([p["delta_p1_tune"] for p in sub], [p["full_tune"]["pn"] - p["full_tune"]["rrf_cc"] for p in sub],
                        color=colors[ds], label=ds, alpha=0.8, s=42)
        axes[1].scatter([p["crossover_strength_tune"] for p in sub], [p["full_tune"]["pn"] - p["full_tune"]["tuned_k"] for p in sub],
                        color=colors[ds], label=ds, alpha=0.8, s=42)
    axes[0].axhline(0, color="gray", linestyle="--", linewidth=1)
    axes[0].set_xlabel("|ΔP@1| (estimated on tuning split)")
    axes[0].set_ylabel("Test nDCG@10: PN-AC-RRF − RRF-CC (dedup)")
    axes[0].set_title(f"Top-Rank Asymmetry vs PN − RRF-CC (ρ={r_dp1_cc.statistic:+.2f})")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].axhline(0, color="gray", linestyle="--", linewidth=1)
    axes[1].set_xlabel("Cumulative Relevance Crossover Strength (tune split)")
    axes[1].set_ylabel("Test nDCG@10: PN-AC-RRF − Tuned RRF(k)")
    axes[1].set_title(f"Crossover Strength vs PN − Tuned RRF (ρ={r_cs_tk.statistic:+.2f})")
    axes[1].grid(alpha=0.3)

    fig.suptitle("V5 Meta-Analysis Across 45 Real BEIR Retrieval Settings (SciFact, NFCorpus, ArguAna)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "v5_meta_analysis.png"), dpi=150)
    plt.close(fig)

    return {
        "n_pairs": len(all_pairs),
        "n_crossover": int(cross_flag.sum()),
        "n10_mean_pn_vs_cc": float(n10_pn_vs_cc.mean()),
        "n10_wins_pn_vs_cc": int((n10_pn_vs_cc > 0).sum()),
        "n10_mean_pn_vs_tk": float(n10_pn_vs_tk.mean()),
        "n10_wins_pn_vs_tk": int((n10_pn_vs_tk > 0).sum()),
        "spearman": {
            "dp1_vs_pn_cc": float(r_dp1_cc.statistic),
            "dp1_vs_pn_tk": float(r_dp1_tk.statistic),
            "crossover_vs_pn_tk": float(r_cs_tk.statistic),
            "oracle_vs_pn_std60": float(r_og_std.statistic),
        },
        "reliability_estimators": est_summary,
    }


def main():
    run_unit_tests()
    all_res = {"datasets": {}, "meta": None}
    all_pairs = []
    for ds in ("scifact", "nfcorpus", "arguana"):
        r = run_dataset(ds, n_reps_low=100, seed=42, top_c=100)
        all_res["datasets"][ds] = r
        all_pairs.extend(r["pairs"])
    all_res["meta"] = meta_analysis(all_pairs)

    out_path = os.path.join(RESULTS_DIR, "v5_validation.json")
    with open(out_path, "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nSaved {out_path} and v5_meta_analysis.png")


if __name__ == "__main__":
    main()
