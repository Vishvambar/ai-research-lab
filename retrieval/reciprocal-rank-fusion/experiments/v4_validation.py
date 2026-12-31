"""
V4 Gold-Standard Validation Suite (applying every critique from the latest review).

Fixes implemented:
  1. pytrec_eval-compatible linear-gain nDCG@10 (default), verified on unit test.
  2. Official disjoint BEIR splits (SciFact: train->test; NFCorpus: dev->test),
     excluding any tuning query whose exact normalized text appears in test.
  3. Complete baseline suite including:
       - Best Single (selected on train labels only)
       - Standard RRF (k=60, 0 params)
       - Tuned RRF (k, 1 param)
       - WRRF fixed k=60 (alpha in [0..1], 1 param)
       - Joint WRRF (alpha in [0..1], k, 2 params)
       - Unnormalized AC-RRF (k1, k2, 2 params)
       - Mass-Normalized MV-AC-RRF (k1, k2, 2 params)
       - PN-AC-RRF (k1, k2, 2 params)
       - Expanded RRF-CC (3 params, STRICTLY contains every PN-AC-RRF config + alpha=0,1)
       - Z-Score CombSUM (raw scores, alpha in [0..1], 1 param)
  4. Exact random tie-breaking expectation (average test score across all tied-optimal
     training configs) and reporting of mean optimal tie counts at n=5, 10.
  5. Top-rank diagnostics: Precision@1, conditional rank-1 disagreements,
     Jaccard@10, RBO(p=0.9), per-query nDCG@10 correlation, and oracle gain.
  6. 200 repetitions per budget n_train in {5, 10, 25, 50, 100, all} on disjoint
     tuning pool evaluated on the FIXED official test set.
  7. Query-level paired bootstrap (10k resamples, Phipson-Smyth +1 floor, Holm-Bonferroni)
     at the full tuning budget on the official test set.
  8. Exploratory check of Reliability-Weighted PN-AC-RRF: q_r = P@1(train), beta in {0,0.5,1,2}.
  9. Re-run specialist+generalist simulator with randomized relevant doc IDs.
"""

import json
import os
import time
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from beir_loader import compute_beir_retrievers, load_beir_tune_eval_splits
from bench_data import simulate_rankings
from fusion_methods import (
    asymmetric_curvature_rrf,
    average_precision,
    holm_bonferroni,
    jaccard_at_k,
    mass_normalized_ac_rrf,
    ndcg_at_k,
    paired_bootstrap_pvalue,
    precision_at_1,
    rank_biased_overlap,
    reliability_weighted_pn_rrf,
    rrf_cc_fuse,
    rrf_fuse,
    score_fuse_zscore,
)

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

K_GRID = [1, 5, 10, 20, 60]
ALPHA_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
ALPHA_CC_BASE = [0.0, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0]


def verify_ndcg_unit_test():
    gt = {"A": 2, "B": 1}
    ranking = ["B", "A"]
    lin = ndcg_at_k(ranking, gt, k=1, gain="linear")
    exp = ndcg_at_k(ranking, gt, k=1, gain="exp")
    assert abs(lin - 0.5) < 1e-9, f"Expected linear nDCG@1=0.5, got {lin}"
    assert abs(exp - (1.0 / 3.0)) < 1e-9, f"Expected exp nDCG@1=0.3333, got {exp}"
    print(f"[PASS] nDCG unit test: linear={lin:.4f} (matches pytrec_eval), exp={exp:.4f}")


def _precompute_matrix(qids, r1_dict, r2_dict, qrels, fn, metric="ndcg10"):
    vals = np.empty(len(qids), dtype=np.float32)
    for i, q in enumerate(qids):
        fused = fn(r1_dict[q], r2_dict[q])
        if metric == "ndcg10":
            vals[i] = ndcg_at_k(fused, qrels[q], k=10, gain="linear")
        else:
            vals[i] = average_precision(fused, qrels[q])
    return vals


def _build_config_matrices(qids, r1_scored, r2_scored, qrels, metric="ndcg10", top_c=100):
    r1_l = {q: [d for d, _ in r1_scored[q][:top_c]] for q in qids}
    r2_l = {q: [d for d, _ in r2_scored[q][:top_c]] for q in qids}
    r1_s = {q: r1_scored[q][:top_c] for q in qids}
    r2_s = {q: r2_scored[q][:top_c] for q in qids}

    mats = {}
    mats["Best Single (train)"] = np.vstack([
        _precompute_matrix(qids, r1_l, r2_l, qrels, lambda a, b: a, metric),
        _precompute_matrix(qids, r1_l, r2_l, qrels, lambda a, b: b, metric),
    ])
    mats["Std RRF (k=60)"] = np.vstack([
        _precompute_matrix(qids, r1_l, r2_l, qrels, lambda a, b: rrf_fuse([a, b], k=60), metric)
    ])
    mats["Tuned RRF (k)"] = np.vstack([
        _precompute_matrix(qids, r1_l, r2_l, qrels, lambda a, b, kk=k: rrf_fuse([a, b], k=kk), metric)
        for k in K_GRID
    ])
    mats["WRRF k=60 (α)"] = np.vstack([
        _precompute_matrix(qids, r1_l, r2_l, qrels, lambda a, b, al=al: rrf_fuse([a, b], k=60, weights=[al, 1.0 - al]), metric)
        for al in ALPHA_GRID
    ])
    mats["Joint WRRF (α,k)"] = np.vstack([
        _precompute_matrix(qids, r1_l, r2_l, qrels, lambda a, b, al=al, kk=k: rrf_fuse([a, b], k=kk, weights=[al, 1.0 - al]), metric)
        for al in ALPHA_GRID for k in K_GRID
    ])
    mats["Unnorm AC-RRF"] = np.vstack([
        _precompute_matrix(qids, r1_l, r2_l, qrels, lambda a, b, x=k1, y=k2: asymmetric_curvature_rrf([a, b], [x, y], peak_normalized=False), metric)
        for k1 in K_GRID for k2 in K_GRID
    ])
    mats["Mass-Norm AC-RRF"] = np.vstack([
        _precompute_matrix(qids, r1_l, r2_l, qrels, lambda a, b, x=k1, y=k2: mass_normalized_ac_rrf([a, b], [x, y], cutoff=top_c), metric)
        for k1 in K_GRID for k2 in K_GRID
    ])
    pn_rows = []
    pn_alphas = []
    for k1 in K_GRID:
        for k2 in K_GRID:
            pn_rows.append(_precompute_matrix(qids, r1_l, r2_l, qrels, lambda a, b, x=k1, y=k2: asymmetric_curvature_rrf([a, b], [x, y], peak_normalized=True), metric))
            pn_alphas.append((k1, k2, (k1 + 1.0) / (k1 + k2 + 2.0)))
    mats["PN-AC-RRF"] = np.vstack(pn_rows)

    # Expanded RRF-CC: strictly contains ALL 25 PN-AC-RRF configs + base alpha grid (incl. 0, 1)
    cc_rows = []
    for al in ALPHA_CC_BASE:
        for k1 in K_GRID:
            for k2 in K_GRID:
                cc_rows.append(_precompute_matrix(qids, r1_l, r2_l, qrels, lambda a, b, a0=al, x=k1, y=k2: rrf_cc_fuse([a, b], [a0, 1.0 - a0], [x, y], cutoff=top_c), metric))
    # Append exact PN-equivalent points so containment is guaranteed
    cc_rows.extend(pn_rows)
    mats["RRF-CC (exp.)"] = np.vstack(cc_rows)

    mats["Z-Score (raw)"] = np.vstack([
        _precompute_matrix(qids, r1_s, r2_s, qrels, lambda a, b, al=al: score_fuse_zscore([a, b], weights=[al, 1.0 - al]), metric)
        for al in ALPHA_GRID
    ])
    return mats


def _eval_expected_random_tie(train_mat, test_mat, idx):
    """
    Exact expectation of test performance under uniform random tie-breaking
    among all configurations achieving the maximum training score.
    Returns (expected_test_vec_or_mean, num_tied_optimal_configs).
    """
    tr_means = train_mat[:, idx].mean(axis=1)
    max_val = tr_means.max()
    tied = np.where(np.isclose(tr_means, max_val, atol=1e-7))[0]
    return test_mat[tied].mean(axis=0), int(len(tied))


def _pair_diagnostics(name, qids, r1_scored, r2_scored, qrels, top_c=100):
    r1_l = {q: [d for d, _ in r1_scored[q][:top_c]] for q in qids}
    r2_l = {q: [d for d, _ in r2_scored[q][:top_c]] for q in qids}
    p1_a = np.array([precision_at_1(r1_l[q], qrels[q]) for q in qids])
    p1_b = np.array([precision_at_1(r2_l[q], qrels[q]) for q in qids])
    a_only = int(np.sum((p1_a == 1) & (p1_b == 0)))
    b_only = int(np.sum((p1_a == 0) & (p1_b == 1)))
    both = int(np.sum((p1_a == 1) & (p1_b == 1)))
    neither = int(np.sum((p1_a == 0) & (p1_b == 0)))

    j10 = float(np.mean([jaccard_at_k(r1_l[q], r2_l[q], k=10) for q in qids]))
    rbo = float(np.mean([rank_biased_overlap(r1_l[q], r2_l[q], p=0.9, max_depth=top_c) for q in qids]))
    n_a = np.array([ndcg_at_k(r1_l[q], qrels[q], k=10, gain="linear") for q in qids])
    n_b = np.array([ndcg_at_k(r2_l[q], qrels[q], k=10, gain="linear") for q in qids])
    eff_corr = float(np.corrcoef(n_a, n_b)[0, 1]) if n_a.std() > 0 and n_b.std() > 0 else 0.0
    oracle_pair = float(np.maximum(n_a, n_b).mean())
    best_single = float(max(n_a.mean(), n_b.mean()))
    oracle_gain = oracle_pair - best_single

    ratio = (a_only / b_only) if b_only > 0 else float("inf")
    print(f"  Diagnostics [{name}] (n={len(qids)}):")
    print(f"    P@1: R1={p1_a.mean()*100:.2f}% | R2={p1_b.mean()*100:.2f}% | R1-only={a_only}, R2-only={b_only} (ratio {ratio:.2f}:1), both={both}, neither={neither}")
    print(f"    Overlap: Jaccard@10={j10:.3f} | RBO(0.9)={rbo:.3f} | eff_corr(nDCG@10)={eff_corr:.3f} | oracle_gain={oracle_gain:+.4f}")
    return {
        "p1_r1": float(p1_a.mean()), "p1_r2": float(p1_b.mean()),
        "r1_only": a_only, "r2_only": b_only, "both": both, "neither": neither,
        "ratio": float(ratio), "jaccard10": j10, "rbo_09": rbo,
        "eff_corr_ndcg10": eff_corr, "oracle_gain": oracle_gain,
    }


def _reliability_pn_check(label, tune_qids, test_qids, r1_tune, r2_tune, tune_qrels, r1_test, r2_test, test_qrels, top_c=100):
    """Exploratory test of q_r^beta * (k_r + 1)/(k_r + r) with q_r = P@1 estimated on train only."""
    q1 = float(np.mean([precision_at_1([d for d, _ in r1_tune[q][:top_c]], tune_qrels[q]) for q in tune_qids]))
    q2 = float(np.mean([precision_at_1([d for d, _ in r2_tune[q][:top_c]], tune_qrels[q]) for q in tune_qids]))
    print(f"  Exploratory Reliability-PN [{label}] (train P@1: q1={q1:.3f}, q2={q2:.3f}):")
    out = {"q1_train_p1": q1, "q2_train_p1": q2, "betas": {}}
    r1_tr = {q: [d for d, _ in r1_tune[q][:top_c]] for q in tune_qids}
    r2_tr = {q: [d for d, _ in r2_tune[q][:top_c]] for q in tune_qids}
    r1_te = {q: [d for d, _ in r1_test[q][:top_c]] for q in test_qids}
    r2_te = {q: [d for d, _ in r2_test[q][:top_c]] for q in test_qids}
    for beta in (0.0, 0.5, 1.0, 2.0):
        best_ks, best_tr = (10, 10), -1.0
        for k1 in K_GRID:
            for k2 in K_GRID:
                m = float(np.mean([
                    ndcg_at_k(reliability_weighted_pn_rrf([r1_tr[q], r2_tr[q]], [k1, k2], [q1, q2], beta=beta, cutoff=top_c), tune_qrels[q], 10, "linear")
                    for q in tune_qids
                ]))
                if m > best_tr:
                    best_tr, best_ks = m, (k1, k2)
        te_score = float(np.mean([
            ndcg_at_k(reliability_weighted_pn_rrf([r1_te[q], r2_te[q]], list(best_ks), [q1, q2], beta=beta, cutoff=top_c), test_qrels[q], 10, "linear")
            for q in test_qids
        ]))
        print(f"    beta={beta:.1f} -> selected ks={best_ks}, test nDCG@10={te_score:.4f}")
        out["betas"][str(beta)] = {"ks": list(best_ks), "test_ndcg10": te_score}
    return out


def run_official_beir_experiment(ds_name, tune_split, n_reps=200, seed=42, top_c=100):
    t0 = time.time()
    ds_dir = os.path.join(DATA_DIR, ds_name)
    corpus, tune_q, tune_qrels, test_q, test_qrels, excluded = load_beir_tune_eval_splits(ds_dir, tune_split, "test")
    print(f"\n================ BEIR {ds_name.upper()} (official {tune_split} -> test) ================")
    print(f"  Docs: {len(corpus)} | Eligible {tune_split} queries: {len(tune_q)} (excluded {excluded} exact overlaps) | Test queries: {len(test_q)}")

    all_queries = {**test_q, **tune_q}
    outs = compute_beir_retrievers(corpus, all_queries, top_c=top_c, lsa_dim=128, seed=seed)

    test_qids = sorted(test_q.keys())
    tune_qids = sorted(tune_q.keys())

    print(f"  Standalone test scores ({ds_name}, linear nDCG@10 matching pytrec_eval):")
    indiv = {}
    for nm in ("bm25", "tfidf_word", "tfidf_bigram", "tfidf_char", "lsa_semantic"):
        nd = float(np.mean([ndcg_at_k([d for d, _ in outs[nm][q]], test_qrels[q], 10, "linear") for q in test_qids]))
        nd_exp = float(np.mean([ndcg_at_k([d for d, _ in outs[nm][q]], test_qrels[q], 10, "exp") for q in test_qids]))
        p1 = float(np.mean([precision_at_1([d for d, _ in outs[nm][q]], test_qrels[q]) for q in test_qids]))
        indiv[nm] = {"ndcg10_linear": nd, "ndcg10_exp": nd_exp, "p1": p1}
        print(f"    {nm:<14}: nDCG@10(linear)={nd:.5f} | nDCG@10(exp)={nd_exp:.5f} | P@1={p1*100:.2f}%")

    ds_res = {"counts": {"docs": len(corpus), "tune": len(tune_q), "excluded": excluded, "test": len(test_q)}, "indiv": indiv, "pairs": {}}

    for pair_key, r1_nm, r2_nm in [("bm25_char", "bm25", "tfidf_char"), ("bm25_lsa", "bm25", "lsa_semantic")]:
        print(f"\n--- {ds_name.upper()}: {r1_nm} + {r2_nm} ---")
        diag = _pair_diagnostics(pair_key, test_qids, outs[r1_nm], outs[r2_nm], test_qrels, top_c=top_c)
        tr_mats = _build_config_matrices(tune_qids, outs[r1_nm], outs[r2_nm], tune_qrels, "ndcg10", top_c=top_c)
        te_mats = _build_config_matrices(test_qids, outs[r1_nm], outs[r2_nm], test_qrels, "ndcg10", top_c=top_c)

        budgets = [5, 10, 25, 50, 100, len(tune_qids)]
        rng = np.random.default_rng(seed)
        draws = {b: [rng.choice(len(tune_qids), size=b, replace=False) for _ in range(n_reps)] if b < len(tune_qids) else [np.arange(len(tune_qids))] for b in budgets}

        header = f"  {'Method':<20} {'#cfg':>4} " + " ".join(f"{('all' if b==len(tune_qids) else 'n='+str(b)):>8}" for b in budgets)
        print(header)
        print("  " + "-" * (len(header) - 2))

        method_summary = {}
        full_test_vecs = {}
        tie_counts_5_10 = {}

        for mname, tr_m in tr_mats.items():
            te_m = te_mats[mname]
            means, stds, tie_means = [], [], []
            for b in budgets:
                b_scores, b_ties = [], []
                for idx in draws[b]:
                    te_vec, n_tied = _eval_expected_random_tie(tr_m, te_m, idx)
                    b_scores.append(float(te_vec.mean()))
                    b_ties.append(n_tied)
                    if b == len(tune_qids):
                        full_test_vecs[mname] = te_vec
                means.append(float(np.mean(b_scores)))
                stds.append(float(np.std(b_scores)))
                tie_means.append(float(np.mean(b_ties)))
            method_summary[mname] = {"n_configs": int(tr_m.shape[0]), "means": means, "stds": stds, "mean_ties": tie_means}
            tie_counts_5_10[mname] = (tie_means[0], tie_means[1])
            print(f"  {mname:<20} {tr_m.shape[0]:>4} " + " ".join(f"{m:>8.4f}" for m in means))

        print(f"  Mean tied-optimal configs at (n=5, n=10): " + ", ".join(f"{k}=({v[0]:.1f},{v[1]:.1f})" for k, v in tie_counts_5_10.items() if k in ("Tuned RRF (k)", "PN-AC-RRF", "RRF-CC (exp.)")))

        # Query-level paired bootstrap on fixed test set at full tuning budget
        pn_v = full_test_vecs["PN-AC-RRF"]
        comps = ["Best Single (train)", "Std RRF (k=60)", "Tuned RRF (k)", "Joint WRRF (α,k)", "Mass-Norm AC-RRF", "RRF-CC (exp.)"]
        raw_ps, stats_all = [], {}
        for cm in comps:
            diff, lo, hi, p = paired_bootstrap_pvalue(pn_v, full_test_vecs[cm], n_boot=10000, seed=42)
            raw_ps.append(p)
            stats_all[cm] = {"diff": diff, "ci": [lo, hi], "p_raw": p}
        for cm, ap in zip(comps, holm_bonferroni(raw_ps)):
            stats_all[cm]["p_holm"] = ap
        print(f"  Query-level paired bootstrap on official test (PN-AC-RRF minus baseline, full {tune_split} tune):")
        for cm in comps:
            s = stats_all[cm]
            print(f"    vs {cm:<20}: Δ={s['diff']:+.4f} 95%CI[{s['ci'][0]:+.4f},{s['ci'][1]:+.4f}] p_holm={s['p_holm']:.4f}")

        rel_ext = _reliability_pn_check(pair_key, tune_qids, test_qids, outs[r1_nm], outs[r2_nm], tune_qrels, outs[r1_nm], outs[r2_nm], test_qrels, top_c=top_c)
        ds_res["pairs"][pair_key] = {
            "diagnostics": diag,
            "budgets": budgets,
            "methods": method_summary,
            "stats_full_tune": stats_all,
            "reliability_pn": rel_ext,
        }

    print(f"  (BEIR {ds_name} elapsed: {time.time() - t0:.1f}s)")
    return ds_res


def run_randomized_simulator(n_reps=200, seed=42):
    """Re-runs specialist+generalist simulator with randomized relevant doc IDs."""
    print("\n================ SIMULATOR (randomized relevant doc IDs) ================")
    rets, gt = simulate_rankings(
        n_queries=600, n_docs=100, n_rel=5,
        signal_strengths=(0.7, 1.5), noise_corr=0.0,
        top_heavy_boost=(3.2, 0.0), seed=seed,
    )
    all_qids = sorted(gt.keys())
    tr_qids, te_qids = all_qids[:300], all_qids[300:]
    tr_mats = _build_config_matrices(tr_qids, rets["R0"], rets["R1"], gt, "map", top_c=100)
    te_mats = _build_config_matrices(te_qids, rets["R0"], rets["R1"], gt, "map", top_c=100)

    budgets = [5, 10, 25, 50, 100, 300]
    rng = np.random.default_rng(seed)
    draws = {b: [rng.choice(len(tr_qids), size=b, replace=False) for _ in range(n_reps)] if b < len(tr_qids) else [np.arange(len(tr_qids))] for b in budgets}

    header = f"  {'Method':<20} {'#cfg':>4} " + " ".join(f"{('all' if b==300 else 'n='+str(b)):>8}" for b in budgets)
    print(header)
    print("  " + "-" * (len(header) - 2))
    method_summary = {}
    full_vecs = {}
    for mname, tr_m in tr_mats.items():
        te_m = te_mats[mname]
        means, stds = [], []
        for b in budgets:
            bs = []
            for idx in draws[b]:
                tv, _ = _eval_expected_random_tie(tr_m, te_m, idx)
                bs.append(float(tv.mean()))
                if b == 300:
                    full_vecs[mname] = tv
            means.append(float(np.mean(bs)))
            stds.append(float(np.std(bs)))
        method_summary[mname] = {"n_configs": int(tr_m.shape[0]), "means": means, "stds": stds}
        print(f"  {mname:<20} {tr_m.shape[0]:>4} " + " ".join(f"{m:>8.4f}" for m in means))

    pn_v = full_vecs["PN-AC-RRF"]
    comps = ["Std RRF (k=60)", "Tuned RRF (k)", "Joint WRRF (α,k)", "Mass-Norm AC-RRF", "RRF-CC (exp.)"]
    raw_ps, stats_all = [], {}
    for cm in comps:
        diff, lo, hi, p = paired_bootstrap_pvalue(pn_v, full_vecs[cm], n_boot=10000, seed=42)
        raw_ps.append(p)
        stats_all[cm] = {"diff": diff, "ci": [lo, hi], "p_raw": p}
    for cm, ap in zip(comps, holm_bonferroni(raw_ps)):
        stats_all[cm]["p_holm"] = ap
    print("  Query-level paired bootstrap on 300 held-out queries (PN-AC-RRF minus baseline):")
    for cm in comps:
        s = stats_all[cm]
        print(f"    vs {cm:<20}: Δ={s['diff']:+.4f} 95%CI[{s['ci'][0]:+.4f},{s['ci'][1]:+.4f}] p_holm={s['p_holm']:.4f}")
    return {"budgets": budgets, "methods": method_summary, "stats_full_tune": stats_all}


def plot_v4_summary(res):
    panels = [
        ("SciFact BM25+Char (train→test)", res["scifact"]["pairs"]["bm25_char"]),
        ("NFCorpus BM25+Char (dev→test)", res["nfcorpus"]["pairs"]["bm25_char"]),
        ("SciFact BM25+LSA (train→test)", res["scifact"]["pairs"]["bm25_lsa"]),
        ("NFCorpus BM25+LSA (dev→test)", res["nfcorpus"]["pairs"]["bm25_lsa"]),
    ]
    styles = {
        "Std RRF (k=60)": ("#7f7f7f", ":", "o"),
        "Tuned RRF (k)": ("#1f77b4", "--", "s"),
        "Mass-Norm AC-RRF": ("#9467bd", "-.", "v"),
        "PN-AC-RRF": ("#d62728", "-", "^"),
        "RRF-CC (exp.)": ("#2ca02c", "-", "D"),
    }
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (title, pdata) in zip(axes.flat, panels):
        bs = pdata["budgets"]
        for mname, (col, ls, mk) in styles.items():
            ax.plot(bs, pdata["methods"][mname]["means"], color=col, linestyle=ls, marker=mk, linewidth=1.8, label=mname)
        ax.set_xscale("log")
        ax.set_xticks(bs)
        ax.set_xticklabels([str(b) if b != bs[-1] else f"all\n({b})" for b in bs], fontsize=8)
        ax.set_xlabel("Labeled tuning queries (disjoint official split)")
        ax.set_ylabel("Test nDCG@10 (linear gain)")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8, loc="lower right")
    fig.suptitle("V4 Official-Split Sample Efficiency (200 reps/budget, exact random tie-break)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "v4_official_splits.png"), dpi=150)
    plt.close(fig)


def main():
    verify_ndcg_unit_test()
    res = {
        "scifact": run_official_beir_experiment("scifact", tune_split="train", n_reps=200, seed=42),
        "nfcorpus": run_official_beir_experiment("nfcorpus", tune_split="dev", n_reps=200, seed=42),
        "simulator_randomized": run_randomized_simulator(n_reps=200, seed=42),
    }
    plot_v4_summary(res)
    out_path = os.path.join(RESULTS_DIR, "v4_validation.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved {out_path} and v4_official_splits.png")


if __name__ == "__main__":
    main()

