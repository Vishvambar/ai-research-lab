"""
Rigorous follow-up ablations to stress-test our strongest finding:
  "Peak-Normalized Asymmetric-Curvature RRF (AC-RRF)" vs jointly-tuned WRRF(w, k),
  plus multi-seed validation, top-heaviness crossover sweep, 5-fold CV on the
  400-doc text corpus, and Decorr-RRF × k interaction.
"""

import json
import os
import numpy as np
from scipy.stats import wilcoxon

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bench_data import build_text_benchmark, compute_text_retriever_outputs, simulate_rankings
from fusion_methods import (
    asymmetric_curvature_rrf,
    average_precision,
    inverse_redundancy_weights,
    mrr_score,
    ndcg_at_k,
    paired_bootstrap_pvalue,
    pairwise_correlation_matrix,
    rrf_fuse,
    score_fuse_zscore,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def _rl(outputs, name, q):
    return [d for d, _ in outputs[name][q]]


def _eval_split(qs, fn, gt):
    aps = [average_precision(fn(q), gt[q]) for q in qs]
    mrrs = [mrr_score(fn(q), gt[q]) for q in qs]
    ndcgs = [ndcg_at_k(fn(q), gt[q], 10) for q in qs]
    return float(np.mean(aps)), float(np.mean(mrrs)), float(np.mean(ndcgs)), aps


def ablation_1_fair_joint_wrrf():
    """
    Fair test across 5 independent seeds:
    Compare AC-RRF (k0, k1) [2 params] vs Jointly-Tuned WRRF (w0, k) [2 params]!
    Both get exact same degrees of freedom and exact same train/test split.
    """
    print("\n=== Ablation 1: AC-RRF (k0, k1) vs Jointly-Tuned WRRF (w0, k) [5 seeds] ===")
    seeds = [10, 20, 30, 40, 50]
    k_grid = [1, 2, 5, 10, 20, 60, 120]
    w_grid = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]

    records = {m: [] for m in ["RRF60", "WRRF_joint", "AC_RRF_peak", "AC_RRF_raw", "ZScore"]}
    mrr_rec = {m: [] for m in records}
    ndcg_rec = {m: [] for m in records}
    all_ac_aps, all_wj_aps = [], []

    for sd in seeds:
        rets, gt = simulate_rankings(
            n_queries=600, n_docs=100, n_rel=5,
            signal_strengths=(0.7, 1.5), noise_corr=0.0,
            top_heavy_boost=(3.2, 0.0), seed=sd,
        )
        qids = sorted(gt.keys())
        tr, te = qids[:300], qids[300:]

        # Tune WRRF (w0, k) jointly on train
        best_wj, best_wj_m = (1.0, 60), -1.0
        for w0 in w_grid:
            for k in k_grid:
                m, _, _, _ = _eval_split(tr, lambda q, w=w0, kk=k: rrf_fuse([_rl(rets, "R0", q), _rl(rets, "R1", q)], k=kk, weights=[w, 1.0]), gt)
                if m > best_wj_m:
                    best_wj_m, best_wj = m, (w0, k)

        # Tune AC-RRF peak-normalized (k0, k1) on train
        best_acp, best_acp_m = (60, 60), -1.0
        for k0 in k_grid:
            for k1 in k_grid:
                m, _, _, _ = _eval_split(tr, lambda q, a=k0, b=k1: asymmetric_curvature_rrf([_rl(rets, "R0", q), _rl(rets, "R1", q)], [a, b], peak_normalized=True), gt)
                if m > best_acp_m:
                    best_acp_m, best_acp = m, (k0, k1)

        # Tune AC-RRF raw (k0, k1) on train
        best_acr, best_acr_m = (60, 60), -1.0
        for k0 in k_grid:
            for k1 in k_grid:
                m, _, _, _ = _eval_split(tr, lambda q, a=k0, b=k1: asymmetric_curvature_rrf([_rl(rets, "R0", q), _rl(rets, "R1", q)], [a, b], peak_normalized=False), gt)
                if m > best_acr_m:
                    best_acr_m, best_acr = m, (k0, k1)

        # Tune Z-Score weight on train
        best_zw, best_zm = 1.0, -1.0
        for w0 in w_grid:
            m, _, _, _ = _eval_split(tr, lambda q, w=w0: score_fuse_zscore([rets["R0"][q], rets["R1"][q]], weights=[w, 1.0]), gt)
            if m > best_zm:
                best_zm, best_zw = m, w0

        for name, fn in [
            ("RRF60", lambda q: rrf_fuse([_rl(rets, "R0", q), _rl(rets, "R1", q)], k=60)),
            ("WRRF_joint", lambda q: rrf_fuse([_rl(rets, "R0", q), _rl(rets, "R1", q)], k=best_wj[1], weights=[best_wj[0], 1.0])),
            ("AC_RRF_peak", lambda q: asymmetric_curvature_rrf([_rl(rets, "R0", q), _rl(rets, "R1", q)], list(best_acp), peak_normalized=True)),
            ("AC_RRF_raw", lambda q: asymmetric_curvature_rrf([_rl(rets, "R0", q), _rl(rets, "R1", q)], list(best_acr), peak_normalized=False)),
            ("ZScore", lambda q: score_fuse_zscore([rets["R0"][q], rets["R1"][q]], weights=[best_zw, 1.0])),
        ]:
            m, mrr, nd, aps = _eval_split(te, fn, gt)
            records[name].append(m)
            mrr_rec[name].append(mrr)
            ndcg_rec[name].append(nd)
            if name == "AC_RRF_peak":
                all_ac_aps.extend(aps)
            if name == "WRRF_joint":
                all_wj_aps.extend(aps)

        print(f"  seed={sd}: WRRF_joint{best_wj}={records['WRRF_joint'][-1]:.4f} | AC_peak{best_acp}={records['AC_RRF_peak'][-1]:.4f} | AC_raw{best_acr}={records['AC_RRF_raw'][-1]:.4f} | ZScore(w={best_zw})={records['ZScore'][-1]:.4f}")

    print("\n  5-Seed Test Summary (mean ± std across 5 seeds, pooled n=1500 test queries):")
    for nm in records:
        print(f"    {nm:<14} MAP={np.mean(records[nm]):.4f} ± {np.std(records[nm]):.4f} | MRR={np.mean(mrr_rec[nm]):.4f} | nDCG@10={np.mean(ndcg_rec[nm]):.4f}")

    diff, lo, hi, p = paired_bootstrap_pvalue(all_ac_aps, all_wj_aps)
    _, wp = wilcoxon(all_ac_aps, all_wj_aps)
    print(f"  Pooled AC_RRF_peak vs WRRF_joint: ΔMAP={diff:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}], boot p={p:.6f}, wilcoxon p={wp:.2e}")

    return {
        "map_means": {k: float(np.mean(v)) for k, v in records.items()},
        "map_stds": {k: float(np.std(v)) for k, v in records.items()},
        "mrr_means": {k: float(np.mean(v)) for k, v in mrr_rec.items()},
        "ndcg_means": {k: float(np.mean(v)) for k, v in ndcg_rec.items()},
        "ac_vs_wrrf_joint": {"diff": diff, "ci": [lo, hi], "boot_p": p, "wilcoxon_p": float(wp)},
    }


def ablation_2_top_heaviness_crossover():
    """Sweep specialist boost from 0.0 (homogeneous) to 4.5 (extreme specialist)."""
    print("\n=== Ablation 2: Top-Heaviness Crossover (AC-RRF vs Joint WRRF vs Z-Score) ===")
    boosts = [0.0, 1.0, 2.0, 2.8, 3.5, 4.5]
    k_grid = [1, 2, 5, 10, 20, 60]
    w_grid = [0.3, 0.6, 1.0, 1.5, 2.5]

    out = {"boosts": boosts, "rrf60": [], "wrrf_joint": [], "ac_rrf": [], "zscore": []}
    print(f"  {'boost':>6} {'RRF60':>8} {'WRRF(w,k)':>10} {'AC-RRF':>8} {'Δ(AC-WRRF)':>11} {'Z-Score':>8}")
    for b in boosts:
        rets, gt = simulate_rankings(
            n_queries=600, n_docs=100, n_rel=5,
            signal_strengths=(0.7 if b > 0 else 1.3, 1.5),
            noise_corr=0.0, top_heavy_boost=(b, 0.0), seed=700 + int(b * 10),
        )
        qids = sorted(gt.keys())
        tr, te = qids[:300], qids[300:]

        bw, bwm = (1.0, 60), -1.0
        for w0 in w_grid:
            for k in k_grid:
                m, _, _, _ = _eval_split(tr, lambda q, w=w0, kk=k: rrf_fuse([_rl(rets, "R0", q), _rl(rets, "R1", q)], k=kk, weights=[w, 1.0]), gt)
                if m > bwm:
                    bwm, bw = m, (w0, k)

        ba, bam = (60, 60), -1.0
        for k0 in k_grid:
            for k1 in k_grid:
                m, _, _, _ = _eval_split(tr, lambda q, x=k0, y=k1: asymmetric_curvature_rrf([_rl(rets, "R0", q), _rl(rets, "R1", q)], [x, y], peak_normalized=True), gt)
                if m > bam:
                    bam, ba = m, (k0, k1)

        bz, bzm = 1.0, -1.0
        for w0 in w_grid:
            m, _, _, _ = _eval_split(tr, lambda q, w=w0: score_fuse_zscore([rets["R0"][q], rets["R1"][q]], weights=[w, 1.0]), gt)
            if m > bzm:
                bzm, bz = m, w0

        m_r60 = _eval_split(te, lambda q: rrf_fuse([_rl(rets, "R0", q), _rl(rets, "R1", q)], k=60), gt)[0]
        m_wj = _eval_split(te, lambda q: rrf_fuse([_rl(rets, "R0", q), _rl(rets, "R1", q)], k=bw[1], weights=[bw[0], 1.0]), gt)[0]
        m_ac = _eval_split(te, lambda q: asymmetric_curvature_rrf([_rl(rets, "R0", q), _rl(rets, "R1", q)], list(ba), peak_normalized=True), gt)[0]
        m_zs = _eval_split(te, lambda q: score_fuse_zscore([rets["R0"][q], rets["R1"][q]], weights=[bz, 1.0]), gt)[0]

        out["rrf60"].append(m_r60)
        out["wrrf_joint"].append(m_wj)
        out["ac_rrf"].append(m_ac)
        out["zscore"].append(m_zs)
        print(f"  {b:>6.1f} {m_r60:>8.4f} {m_wj:>10.4f} {m_ac:>8.4f} {m_ac - m_wj:>+11.4f} {m_zs:>8.4f}  (AC={ba}, WRRF={bw})")

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(boosts, out["rrf60"], marker="o", linestyle=":", label="Std RRF (k=60)")
    ax.plot(boosts, out["wrrf_joint"], marker="s", linewidth=2, label="Jointly-Tuned WRRF (w, k)")
    ax.plot(boosts, out["ac_rrf"], marker="^", linewidth=2.2, label="Peak-Norm AC-RRF (k0, k1)")
    ax.plot(boosts, out["zscore"], marker="d", linestyle="--", label="Z-Score CombSUM (oracle scores)")
    ax.set_xlabel("Specialist Top-Heavy Spike Boost (0 = homogeneous, 4.5 = extreme specialist)")
    ax.set_ylabel("Held-Out Test MAP (n=300 queries)")
    ax.set_title("Asymmetric Rank Curvature (AC-RRF) vs Scalar-Weighted RRF")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "ablation_acrrf_crossover.png"), dpi=150)
    plt.close(fig)
    return out


def ablation_3_text_corpus_decorr_k_and_cv():
    """On the 400-doc text corpus, sweep k × Decorr and test AC-RRF with 5-fold CV."""
    print("\n=== Ablation 3: Text Corpus Decorr-RRF × k Interaction ===")
    docs, queries, gt, regime, _ = build_text_benchmark(seed=42)
    outputs = compute_text_retriever_outputs(docs, queries)
    qids = sorted(queries.keys())
    names, corr_mat = pairwise_correlation_matrix(outputs, qids=qids, method="spearman")
    w_g1 = inverse_redundancy_weights(corr_mat, gamma=1.0)
    w_g2 = inverse_redundancy_weights(corr_mat, gamma=2.0)

    ks = [1, 3, 5, 10, 20, 40, 60]
    print(f"  {'k':>4} {'Std-RRF':>9} {'Decorr(γ=1)':>12} {'Decorr(γ=2)':>12} {'Dec2 nDCG10':>12} {'Std nDCG10':>11}")
    grid = []
    for k in ks:
        m_s, _, n_s, _ = _eval_split(qids, lambda q, kk=k: rrf_fuse([_rl(outputs, nm, q) for nm in names], k=kk), gt)
        m_1, _, n_1, _ = _eval_split(qids, lambda q, kk=k: rrf_fuse([_rl(outputs, nm, q) for nm in names], k=kk, weights=w_g1), gt)
        m_2, _, n_2, _ = _eval_split(qids, lambda q, kk=k: rrf_fuse([_rl(outputs, nm, q) for nm in names], k=kk, weights=w_g2), gt)
        print(f"  {k:>4} {m_s:>9.4f} {m_1:>12.4f} {m_2:>12.4f} {n_2:>12.4f} {n_s:>11.4f}")
        grid.append({"k": k, "std_map": m_s, "d1_map": m_1, "d2_map": m_2, "d2_ndcg10": n_2, "std_ndcg10": n_s})

    # Direct comparison: Best single (tfidf_char=0.4042) vs Decorr-RRF(k=10, γ=2)
    best_single_aps = [average_precision(_rl(outputs, "tfidf_char", q), gt[q]) for q in qids]
    dec_k10_aps = [average_precision(rrf_fuse([_rl(outputs, nm, q) for nm in names], k=10, weights=w_g2), gt[q]) for q in qids]
    std_k60_aps = [average_precision(rrf_fuse([_rl(outputs, nm, q) for nm in names], k=60), gt[q]) for q in qids]
    diff_vs_std, lo1, hi1, p1 = paired_bootstrap_pvalue(dec_k10_aps, std_k60_aps)
    diff_vs_best, lo2, hi2, p2 = paired_bootstrap_pvalue(dec_k10_aps, best_single_aps)
    print(f"\n  Decorr-RRF(k=10, γ=2) = {np.mean(dec_k10_aps):.4f}")
    print(f"    vs Std RRF(k=60)    : ΔMAP={diff_vs_std:+.4f}, 95% CI [{lo1:+.4f}, {hi1:+.4f}], boot p={p1:.4f}")
    print(f"    vs best single char : ΔMAP={diff_vs_best:+.4f}, 95% CI [{lo2:+.4f}, {hi2:+.4f}], boot p={p2:.4f}")

    # Quick AC-RRF check on text corpus: lexical family (flat k=60) vs char/semantic (steep k=10)
    # Wait: test both directions in 2-retriever pair (bm25 + lsa_semantic) with 4-fold CV
    print("\n  --- 4-Fold CV on (bm25 + lsa_semantic) text pair ---")
    rng = np.random.default_rng(42)
    perm = rng.permutation(qids)
    folds = np.array_split(perm, 4)
    k_opts = [2, 5, 10, 20, 60]
    std_cv, wj_cv, ac_cv = [], [], []
    for f_idx in range(4):
        te = list(folds[f_idx])
        tr = [q for i, fl in enumerate(folds) if i != f_idx for q in fl]
        std_cv.extend(_eval_split(te, lambda q: rrf_fuse([_rl(outputs, "bm25", q), _rl(outputs, "lsa_semantic", q)], k=60), gt)[3])
        bw, bwm = (1.0, 60), -1.0
        for w0 in [0.5, 1.0, 1.5, 2.0]:
            for k in k_opts:
                m = _eval_split(tr, lambda q, w=w0, kk=k: rrf_fuse([_rl(outputs, "bm25", q), _rl(outputs, "lsa_semantic", q)], k=kk, weights=[w, 1.0]), gt)[0]
                if m > bwm:
                    bwm, bw = m, (w0, k)
        wj_cv.extend(_eval_split(te, lambda q: rrf_fuse([_rl(outputs, "bm25", q), _rl(outputs, "lsa_semantic", q)], k=bw[1], weights=[bw[0], 1.0]), gt)[3])
        ba, bam = (60, 60), -1.0
        for k0 in k_opts:
            for k1 in k_opts:
                m = _eval_split(tr, lambda q, a=k0, b=k1: asymmetric_curvature_rrf([_rl(outputs, "bm25", q), _rl(outputs, "lsa_semantic", q)], [a, b], peak_normalized=True), gt)[0]
                if m > bam:
                    bam, ba = m, (k0, k1)
        ac_cv.extend(_eval_split(te, lambda q: asymmetric_curvature_rrf([_rl(outputs, "bm25", q), _rl(outputs, "lsa_semantic", q)], list(ba), peak_normalized=True), gt)[3])

    print(f"    bm25 alone       MAP={np.mean([average_precision(_rl(outputs, 'bm25', q), gt[q]) for q in qids]):.4f}")
    print(f"    lsa alone        MAP={np.mean([average_precision(_rl(outputs, 'lsa_semantic', q), gt[q]) for q in qids]):.4f}")
    print(f"    Std RRF(k=60) CV MAP={np.mean(std_cv):.4f}")
    print(f"    WRRF(w,k) CV     MAP={np.mean(wj_cv):.4f}")
    print(f"    AC-RRF(k0,k1) CV MAP={np.mean(ac_cv):.4f}")

    return {"decorr_k_grid": grid, "cv_bm25_lsa": {"std": float(np.mean(std_cv)), "wrrf_joint": float(np.mean(wj_cv)), "ac_rrf": float(np.mean(ac_cv))}}


def main():
    res = {
        "ablation1": ablation_1_fair_joint_wrrf(),
        "ablation2": ablation_2_top_heaviness_crossover(),
        "ablation3": ablation_3_text_corpus_decorr_k_and_cv(),
    }
    with open(os.path.join(RESULTS_DIR, "ablation_results.json"), "w") as f:
        json.dump(res, f, indent=2)
    print("\nSaved ablation_results.json and ablation_acrrf_crossover.png")


if __name__ == "__main__":
    main()

