"""
Comprehensive 6-direction experimental suite for Reciprocal Rank Fusion (RRF).

Experiments:
  Exp 1: Diversity & Complementarity Phase Diagram (when does RRF beat best single?)
  Exp 2: Rank Constant k Inversion (how k* shifts with M, asymmetry, relevance density)
  Exp 3: Truncation / Absence Asymmetry (zero-imputed vs tail-imputed RRF across C)
  Exp 4: Asymmetric Rank Curvature (k_r) vs Uniform Weighted RRF (w_r) on specialists
  Exp 5: The Correlated Majority Trap & Unsupervised Decorrelation-Weighted RRF
  Exp 6: Head-to-Head on Multi-Domain Text Corpus (80 queries, 400 docs, 4 regimes)
         with paired bootstrap 95% CIs and Wilcoxon signed-rank tests.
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
    agreement_adaptive_rrf,
    asymmetric_curvature_rrf,
    average_precision,
    borda_count,
    comb_mnz,
    decorrelated_rrf,
    inverse_redundancy_weights,
    mean_average_precision,
    mrr_score,
    ndcg_at_k,
    paired_bootstrap_pvalue,
    pairwise_correlation_matrix,
    recall_at_k,
    rrf_fuse,
    score_fuse_dbsf,
    score_fuse_minmax,
    score_fuse_zscore,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def _rank_list(outputs, name, qid):
    return [d for d, _ in outputs[name][qid]]


def _eval_ap_list(rankings_by_q, gt):
    return [average_precision(rankings_by_q[q], gt[q]) for q in sorted(gt.keys())]


# ---------------------------------------------------------------------------
# Exp 1: Diversity & Complementarity Phase Diagram
# ---------------------------------------------------------------------------
def exp1_phase_diagram():
    print("\n=== Exp 1: Diversity & Complementarity Phase Diagram ===")
    corrs = [0.0, 0.25, 0.5, 0.75, 0.9, 0.98]
    gaps = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]  # signal_B = 1.6 - gap
    grid_delta = np.zeros((len(gaps), len(corrs)))

    for i, gap in enumerate(gaps):
        for j, rho in enumerate(corrs):
            rets, gt = simulate_rankings(
                n_queries=300,
                n_docs=100,
                n_rel=5,
                signal_strengths=(1.6, 1.6 - gap),
                noise_corr=rho,
                seed=100 + i * 10 + j,
            )
            qids = sorted(gt.keys())
            r0 = {q: _rank_list(rets, "R0", q) for q in qids}
            r1 = {q: _rank_list(rets, "R1", q) for q in qids}
            rf = {q: rrf_fuse([r0[q], r1[q]], k=60) for q in qids}
            best_single = max(mean_average_precision(r0, gt), mean_average_precision(r1, gt))
            map_rrf = mean_average_precision(rf, gt)
            grid_delta[i, j] = map_rrf - best_single

    print("Delta MAP (RRF k=60 minus Best Single Retriever):")
    header = "gap\\rho  " + "  ".join(f"{r:>7.2f}" for r in corrs)
    print(header)
    for i, gap in enumerate(gaps):
        row = f"{gap:<8.2f} " + "  ".join(f"{grid_delta[i, j]:>+7.4f}" for j in range(len(corrs)))
        print(row)

    # Plot heatmap
    fig, ax = plt.subplots(figsize=(7.5, 5))
    im = ax.imshow(grid_delta, cmap="RdBu", vmin=-0.12, vmax=0.12, aspect="auto")
    ax.set_xticks(range(len(corrs)))
    ax.set_xticklabels([f"{c:.2f}" for c in corrs])
    ax.set_yticks(range(len(gaps)))
    ax.set_yticklabels([f"{g:.1f}" for g in gaps])
    ax.set_xlabel("Noise Error Correlation (ρ)")
    ax.set_ylabel("Strength Asymmetry (Δ signal = s_A - s_B)")
    ax.set_title("RRF (k=60) Gain over Best Single Retriever (ΔMAP)")
    for i in range(len(gaps)):
        for j in range(len(corrs)):
            ax.text(j, i, f"{grid_delta[i, j]:+.3f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="ΔMAP")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "exp1_phase_diagram.png"), dpi=150)
    plt.close(fig)

    return {"corrs": corrs, "gaps": gaps, "delta_map": grid_delta.tolist()}


# ---------------------------------------------------------------------------
# Exp 2: Rank Constant k Inversion Effect
# ---------------------------------------------------------------------------
def exp2_k_inversion():
    print("\n=== Exp 2: Rank Constant k Inversion Effect ===")
    ks = [1, 2, 5, 10, 20, 40, 60, 100, 200]
    scenarios = {
        "M=2 equal (s=1.4)": dict(signal_strengths=(1.4, 1.4), n_rel=5, noise_corr=0.0),
        "M=5 equal (s=1.2)": dict(signal_strengths=(1.2,)*5, n_rel=5, noise_corr=0.0),
        "M=2 single-rel (n_rel=1)": dict(signal_strengths=(1.4, 1.4), n_rel=1, noise_corr=0.0),
        "M=2 many-rel (n_rel=15)": dict(signal_strengths=(1.4, 1.4), n_rel=15, noise_corr=0.0),
        "M=2 specialist+generalist": dict(signal_strengths=(0.8, 1.5), n_rel=5, noise_corr=0.0, top_heavy_boost=(3.0, 0.0)),
        "M=2 asymmetric (1.8 vs 1.0)": dict(signal_strengths=(1.8, 1.0), n_rel=5, noise_corr=0.0),
    }

    out = {}
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True)
    for ax, (label, params) in zip(axes.flat, scenarios.items()):
        rets, gt = simulate_rankings(n_queries=400, n_docs=100, seed=2026, **params)
        qids = sorted(gt.keys())
        names = list(rets.keys())
        maps = []
        mrrs = []
        for k in ks:
            rf = {q: rrf_fuse([_rank_list(rets, nm, q) for nm in names], k=k) for q in qids}
            maps.append(mean_average_precision(rf, gt))
            mrrs.append(float(np.mean([mrr_score(rf[q], gt[q]) for q in qids])))
        best_k_map = ks[int(np.argmax(maps))]
        best_k_mrr = ks[int(np.argmax(mrrs))]
        print(f"  {label:<28} -> best k(MAP)={best_k_map:<3} ({max(maps):.4f}) | best k(MRR)={best_k_mrr:<3} ({max(mrrs):.4f}) | k=60 MAP={maps[ks.index(60)]:.4f}")
        out[label] = {"ks": ks, "map": maps, "mrr": mrrs, "best_k_map": best_k_map, "best_k_mrr": best_k_mrr}
        ax.plot(ks, maps, marker="o", label="MAP")
        ax.plot(ks, mrrs, marker="s", linestyle="--", label="MRR")
        ax.axvline(60, color="gray", linestyle=":", linewidth=1)
        ax.set_xscale("log")
        ax.set_title(label, fontsize=9)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("Rank constant k (log scale)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Score")
    fig.suptitle("RRF Rank Constant (k) Sensitivity Across Regimes", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "exp2_k_inversion.png"), dpi=150)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Exp 3: Truncation / Absence Asymmetry (Zero vs Tail Imputation)
# ---------------------------------------------------------------------------
def exp3_truncation():
    print("\n=== Exp 3: Truncation / Absence Asymmetry (Zero vs Tail Impute) ===")
    cutoffs = [5, 10, 15, 20, 30, 50, 100]
    rets, gt = simulate_rankings(
        n_queries=400, n_docs=100, n_rel=8,
        signal_strengths=(1.5, 1.5, 1.5), noise_corr=0.0, seed=303,
    )
    qids = sorted(gt.keys())
    names = list(rets.keys())

    zero_maps, tail_maps = [], []
    zero_ndcgs, tail_ndcgs = [], []
    print(f"  {'C':>4} {'Zero-MAP':>10} {'Tail-MAP':>10} {'Diff':>8} {'Zero-nDCG10':>12} {'Tail-nDCG10':>12}")
    for c in cutoffs:
        rf_z = {q: rrf_fuse([_rank_list(rets, nm, q) for nm in names], k=60, cutoff=c, tail_impute=False) for q in qids}
        rf_t = {q: rrf_fuse([_rank_list(rets, nm, q) for nm in names], k=60, cutoff=c, tail_impute=True) for q in qids}
        zm, tm = mean_average_precision(rf_z, gt), mean_average_precision(rf_t, gt)
        zn = float(np.mean([ndcg_at_k(rf_z[q], gt[q], 10) for q in qids]))
        tn = float(np.mean([ndcg_at_k(rf_t[q], gt[q], 10) for q in qids]))
        zero_maps.append(zm); tail_maps.append(tm)
        zero_ndcgs.append(zn); tail_ndcgs.append(tn)
        print(f"  {c:>4} {zm:>10.4f} {tm:>10.4f} {tm - zm:>+8.4f} {zn:>12.4f} {tn:>12.4f}")

    return {"cutoffs": cutoffs, "zero_map": zero_maps, "tail_map": tail_maps, "zero_ndcg10": zero_ndcgs, "tail_ndcg10": tail_ndcgs}


# ---------------------------------------------------------------------------
# Exp 4: Asymmetric Rank Curvature (k_r) vs Uniform Weighted RRF (w_r)
# ---------------------------------------------------------------------------
def exp4_asymmetric_curvature():
    print("\n=== Exp 4: Asymmetric Rank Curvature (k_r) vs Weighted RRF (w_r) ===")
    # Retriever 0: high-precision specialist (low avg signal, huge boost on 1 relevant doc)
    # Retriever 1: broad generalist (strong avg signal, no spike)
    rets, gt = simulate_rankings(
        n_queries=600, n_docs=100, n_rel=5,
        signal_strengths=(0.7, 1.5),
        noise_corr=0.0,
        top_heavy_boost=(3.2, 0.0),
        seed=404,
    )
    qids = sorted(gt.keys())
    train_q, test_q = qids[:300], qids[300:]

    def eval_on(qs, fn):
        maps = [average_precision(fn(q), gt[q]) for q in qs]
        mrrs = [mrr_score(fn(q), gt[q]) for q in qs]
        ndcgs = [ndcg_at_k(fn(q), gt[q], 10) for q in qs]
        return float(np.mean(maps)), float(np.mean(mrrs)), float(np.mean(ndcgs)), maps

    r0_m, r0_mrr, r0_n, _ = eval_on(test_q, lambda q: _rank_list(rets, "R0", q))
    r1_m, r1_mrr, r1_n, _ = eval_on(test_q, lambda q: _rank_list(rets, "R1", q))
    eq_m, eq_mrr, eq_n, eq_aps = eval_on(test_q, lambda q: rrf_fuse([_rank_list(rets, "R0", q), _rank_list(rets, "R1", q)], k=60))

    # Tune WRRF w0 on train split (k=60)
    best_w, best_wm = 1.0, -1.0
    for w0 in np.linspace(0.2, 3.0, 15):
        m, _, _, _ = eval_on(train_q, lambda q, w=w0: rrf_fuse([_rank_list(rets, "R0", q), _rank_list(rets, "R1", q)], k=60, weights=[w, 1.0]))
        if m > best_wm:
            best_wm, best_w = m, float(w0)
    w_m, w_mrr, w_n, w_aps = eval_on(test_q, lambda q: rrf_fuse([_rank_list(rets, "R0", q), _rank_list(rets, "R1", q)], k=60, weights=[best_w, 1.0]))

    # Tune global k on train split
    best_gk, best_gm = 60, -1.0
    for gk in [1, 2, 5, 10, 20, 40, 60, 100]:
        m, _, _, _ = eval_on(train_q, lambda q, k=gk: rrf_fuse([_rank_list(rets, "R0", q), _rank_list(rets, "R1", q)], k=k))
        if m > best_gm:
            best_gm, best_gk = m, gk
    gk_m, gk_mrr, gk_n, gk_aps = eval_on(test_q, lambda q: rrf_fuse([_rank_list(rets, "R0", q), _rank_list(rets, "R1", q)], k=best_gk))

    # Tune asymmetric curvature (k0, k1) on train split (peak_normalized=True)
    k_grid = [1, 2, 5, 10, 20, 60, 120]
    best_ks, best_am = (60, 60), -1.0
    for k0 in k_grid:
        for k1 in k_grid:
            m, _, _, _ = eval_on(train_q, lambda q, a=k0, b=k1: asymmetric_curvature_rrf([_rank_list(rets, "R0", q), _rank_list(rets, "R1", q)], [a, b], peak_normalized=True))
            if m > best_am:
                best_am, best_ks = m, (k0, k1)
    ac_m, ac_mrr, ac_n, ac_aps = eval_on(test_q, lambda q: asymmetric_curvature_rrf([_rank_list(rets, "R0", q), _rank_list(rets, "R1", q)], list(best_ks), peak_normalized=True))

    print(f"  {'Method':<28} {'MAP':>8} {'MRR':>8} {'nDCG@10':>9}")
    print(f"  {'Specialist (R0)':<28} {r0_m:>8.4f} {r0_mrr:>8.4f} {r0_n:>9.4f}")
    print(f"  {'Generalist (R1)':<28} {r1_m:>8.4f} {r1_mrr:>8.4f} {r1_n:>9.4f}")
    print(f"  {'RRF (k=60)':<28} {eq_m:>8.4f} {eq_mrr:>8.4f} {eq_n:>9.4f}")
    print(f"  {'Tuned global k='+str(best_gk):<28} {gk_m:>8.4f} {gk_mrr:>8.4f} {gk_n:>9.4f}")
    print(f"  {f'Tuned WRRF w0={best_w:.2f}':<28} {w_m:>8.4f} {w_mrr:>8.4f} {w_n:>9.4f}")
    print(f"  {f'AC-RRF ks={best_ks}':<28} {ac_m:>8.4f} {ac_mrr:>8.4f} {ac_n:>9.4f}")

    diff, lo, hi, p = paired_bootstrap_pvalue(ac_aps, w_aps)
    w_stat, w_pval = wilcoxon(ac_aps, w_aps)
    print(f"  AC-RRF vs Tuned WRRF: ΔMAP={diff:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}], boot p={p:.4f}, wilcoxon p={w_pval:.4f}")

    return {
        "specialist": (r0_m, r0_mrr, r0_n),
        "generalist": (r1_m, r1_mrr, r1_n),
        "rrf_60": (eq_m, eq_mrr, eq_n),
        "tuned_global_k": {"k": best_gk, "scores": (gk_m, gk_mrr, gk_n)},
        "tuned_wrrf": {"w0": best_w, "scores": (w_m, w_mrr, w_n)},
        "ac_rrf": {"ks": best_ks, "scores": (ac_m, ac_mrr, ac_n)},
        "ac_vs_wrrf": {"diff": diff, "ci": [lo, hi], "boot_p": p, "wilcoxon_p": float(w_pval)},
    }


# ---------------------------------------------------------------------------
# Exp 5: The Correlated Majority Trap & Unsupervised Decorrelation-RRF
# ---------------------------------------------------------------------------
def exp5_correlated_majority():
    print("\n=== Exp 5: Correlated Majority Trap & Unsupervised Decorr-RRF ===")
    # Family A: c correlated clones (rho = 0.90) of equal signal s=1.4
    # Family B: 1 orthogonal retriever (rho = 0.0) of equal signal s=1.4
    clone_counts = [1, 2, 3, 4, 6, 8]
    results = {"clones": clone_counts, "rrf": [], "decorr_g1": [], "decorr_g2": [], "best_pair": [], "decorr_vs_rrf_p": []}

    print(f"  {'Clones':>6} {'Std-RRF':>9} {'Decorr(γ=1)':>12} {'Decorr(γ=2)':>12} {'Ideal-2':>9} {'Δ(γ=2)':>9} {'boot-p':>8}")
    for c in clone_counts:
        M = c + 1
        Sigma = np.eye(M)
        for i in range(c):
            for j in range(c):
                if i != j:
                    Sigma[i, j] = 0.90
        rets, gt = simulate_rankings(
            n_queries=500, n_docs=100, n_rel=5,
            signal_strengths=(1.4,) * M,
            corr_matrix=Sigma,
            seed=500 + c,
        )
        qids = sorted(gt.keys())
        names = list(rets.keys())
        _, corr_hat = pairwise_correlation_matrix(rets, qids=qids, method="spearman")

        rrf_aps, d1_aps, d2_aps, ideal_aps = [], [], [], []
        for q in qids:
            rlists = [_rank_list(rets, nm, q) for nm in names]
            rrf_aps.append(average_precision(rrf_fuse(rlists, k=60), gt[q]))
            d1_aps.append(average_precision(decorrelated_rrf(rlists, k=60, corr_matrix=corr_hat, gamma=1.0), gt[q]))
            d2_aps.append(average_precision(decorrelated_rrf(rlists, k=60, corr_matrix=corr_hat, gamma=2.0), gt[q]))
            ideal_aps.append(average_precision(rrf_fuse([rlists[0], rlists[-1]], k=60), gt[q]))

        m_rrf, m_d1, m_d2, m_id = np.mean(rrf_aps), np.mean(d1_aps), np.mean(d2_aps), np.mean(ideal_aps)
        diff, lo, hi, p = paired_bootstrap_pvalue(d2_aps, rrf_aps)
        print(f"  {c:>6} {m_rrf:>9.4f} {m_d1:>12.4f} {m_d2:>12.4f} {m_id:>9.4f} {diff:>+9.4f} {p:>8.4f}")
        results["rrf"].append(float(m_rrf))
        results["decorr_g1"].append(float(m_d1))
        results["decorr_g2"].append(float(m_d2))
        results["best_pair"].append(float(m_id))
        results["decorr_vs_rrf_p"].append(float(p))

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(clone_counts, results["rrf"], marker="o", label="Standard RRF (k=60)", linewidth=2)
    ax.plot(clone_counts, results["decorr_g1"], marker="s", label="Decorr-RRF (γ=1, label-free)", linewidth=2)
    ax.plot(clone_counts, results["decorr_g2"], marker="^", label="Decorr-RRF (γ=2, label-free)", linewidth=2)
    ax.plot(clone_counts, results["best_pair"], linestyle="--", color="black", label="Ideal 2-Family Oracle (1 clone + 1 orth.)")
    ax.set_xlabel("Number of Correlated Family-A Retrievers (ρ=0.90) vs 1 Orthogonal Retriever")
    ax.set_ylabel("MAP (n=500 queries)")
    ax.set_title("The Correlated Majority Trap & Unsupervised Decorrelation-RRF")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "exp5_correlated_majority.png"), dpi=150)
    plt.close(fig)

    # Also test asymmetric strength: what if the correlated majority is WEAKER than the orthogonal one?
    print("\n  --- Sub-test: Correlated Majority (3 weaker, s=1.1, ρ=0.9) vs 1 stronger orth. (s=1.5) ---")
    Sigma_sub = np.array([
        [1.0, 0.9, 0.9, 0.0],
        [0.9, 1.0, 0.9, 0.0],
        [0.9, 0.9, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    rets_s, gt_s = simulate_rankings(
        n_queries=500, n_docs=100, n_rel=5,
        signal_strengths=(1.1, 1.1, 1.1, 1.5), corr_matrix=Sigma_sub, seed=555,
    )
    qids_s = sorted(gt_s.keys())
    names_s = list(rets_s.keys())
    _, corr_s = pairwise_correlation_matrix(rets_s, qids=qids_s)
    w_d1 = inverse_redundancy_weights(corr_s, gamma=1.0)
    w_d2 = inverse_redundancy_weights(corr_s, gamma=2.0)

    rrf_s, d1_s, d2_s, orth_s = [], [], [], []
    for q in qids_s:
        rl = [_rank_list(rets_s, nm, q) for nm in names_s]
        orth_s.append(average_precision(rl[3], gt_s[q]))
        rrf_s.append(average_precision(rrf_fuse(rl, k=60), gt_s[q]))
        d1_s.append(average_precision(rrf_fuse(rl, k=60, weights=w_d1), gt_s[q]))
        d2_s.append(average_precision(rrf_fuse(rl, k=60, weights=w_d2), gt_s[q]))
    print(f"  Strong orth. alone: {np.mean(orth_s):.4f}")
    print(f"  Standard RRF:       {np.mean(rrf_s):.4f} (weights=[1,1,1,1])")
    print(f"  Decorr-RRF (γ=1):   {np.mean(d1_s):.4f} (weights={np.round(w_d1, 2).tolist()})")
    print(f"  Decorr-RRF (γ=2):   {np.mean(d2_s):.4f} (weights={np.round(w_d2, 2).tolist()})")
    diff_s, lo_s, hi_s, p_s = paired_bootstrap_pvalue(d1_s, rrf_s)
    print(f"  Decorr(γ=1) vs RRF: ΔMAP={diff_s:+.4f}, 95% CI [{lo_s:+.4f}, {hi_s:+.4f}], boot p={p_s:.4f}")
    results["subtest_weaker_majority"] = {
        "orth_only": float(np.mean(orth_s)),
        "std_rrf": float(np.mean(rrf_s)),
        "decorr_g1": float(np.mean(d1_s)),
        "decorr_g2": float(np.mean(d2_s)),
        "diff_g1_vs_rrf": diff_s,
        "ci_g1_vs_rrf": [lo_s, hi_s],
        "p_g1_vs_rrf": p_s,
    }
    return results


# ---------------------------------------------------------------------------
# Exp 6: Multi-Domain Text Corpus Head-to-Head (400 docs, 80 queries, 4 regimes)
# ---------------------------------------------------------------------------
def exp6_text_corpus():
    print("\n=== Exp 6: Multi-Domain Text Corpus (400 docs, 80 queries, 4 regimes) ===")
    docs, queries, gt, regime, _ = build_text_benchmark(seed=42)
    outputs = compute_text_retriever_outputs(docs, queries)
    qids = sorted(queries.keys())
    all_names = list(outputs.keys())

    # Print individual retriever performance
    print("\n  Individual Retrievers (Overall & By Query Regime MAP):")
    print(f"  {'Retriever':<15} {'MAP':>7} {'nDCG@10':>8} {'R@10':>7} | {'exact':>7} {'morph':>7} {'syn':>7} {'hard':>7}")
    indiv = {}
    for nm in all_names:
        aps = [average_precision(_rank_list(outputs, nm, q), gt[q]) for q in qids]
        ndcgs = [ndcg_at_k(_rank_list(outputs, nm, q), gt[q], 10) for q in qids]
        recs = [recall_at_k(_rank_list(outputs, nm, q), gt[q], 10) for q in qids]
        by_reg = {}
        for reg in ("exact", "morph", "synonym", "hard_neg"):
            by_reg[reg] = float(np.mean([average_precision(_rank_list(outputs, nm, q), gt[q]) for q in qids if regime[q] == reg]))
        indiv[nm] = {"map": float(np.mean(aps)), "ndcg10": float(np.mean(ndcgs)), "r10": float(np.mean(recs)), "by_regime": by_reg}
        print(f"  {nm:<15} {np.mean(aps):>7.4f} {np.mean(ndcgs):>8.4f} {np.mean(recs):>7.4f} | {by_reg['exact']:>7.4f} {by_reg['morph']:>7.4f} {by_reg['synonym']:>7.4f} {by_reg['hard_neg']:>7.4f}")

    # Correlation matrix among the 5 retrievers
    names, corr_mat = pairwise_correlation_matrix(outputs, qids=qids, method="spearman")
    print("\n  Pairwise Spearman Rank Correlation Matrix (Corpus-level):")
    print("  " + f"{'':<14}" + "".join(f"{n[:10]:>12}" for n in names))
    for i, nm in enumerate(names):
        print("  " + f"{nm:<14}" + "".join(f"{corr_mat[i, j]:>12.3f}" for j in range(len(names))))

    # Unsupervised decorrelation weights on all 5 retrievers
    w_dec1 = inverse_redundancy_weights(corr_mat, gamma=1.0)
    w_dec2 = inverse_redundancy_weights(corr_mat, gamma=2.0)
    print(f"\n  Label-free Decorr weights (γ=1): {dict(zip(names, np.round(w_dec1, 3).tolist()))}")
    print(f"  Label-free Decorr weights (γ=2): {dict(zip(names, np.round(w_dec2, 3).tolist()))}")

    # Evaluate fusion methods over the imbalanced ensemble:
    # 3 correlated lexical (tfidf_word, bm25, tfidf_bigram) + 1 morph (tfidf_char) + 1 semantic (lsa_semantic)
    methods = {
        "Std RRF (k=60)":        lambda q: rrf_fuse([_rank_list(outputs, n, q) for n in names], k=60),
        "Std RRF (k=10)":        lambda q: rrf_fuse([_rank_list(outputs, n, q) for n in names], k=10),
        "Agree-Adaptive k(q)":   lambda q: agreement_adaptive_rrf([_rank_list(outputs, n, q) for n in names], k_low=5, k_high=80),
        "Decorr-RRF (γ=1)":      lambda q: rrf_fuse([_rank_list(outputs, n, q) for n in names], k=60, weights=w_dec1),
        "Decorr-RRF (γ=2)":      lambda q: rrf_fuse([_rank_list(outputs, n, q) for n in names], k=60, weights=w_dec2),
        "Decorr-RRF (per-q)":    lambda q: decorrelated_rrf([_rank_list(outputs, n, q) for n in names], k=60, corr_matrix=None, gamma=1.0),
        "Min-Max CombSUM":       lambda q: score_fuse_minmax([outputs[n][q] for n in names]),
        "Z-Score CombSUM":       lambda q: score_fuse_zscore([outputs[n][q] for n in names]),
        "DBSF (mu±3sd)":         lambda q: score_fuse_dbsf([outputs[n][q] for n in names]),
        "CombMNZ (top-20)":      lambda q: comb_mnz([outputs[n][q] for n in names], cutoff=20),
        "Borda Count":           lambda q: borda_count([_rank_list(outputs, n, q) for n in names]),
        "Imbal: 3lex+1lsa RRF":  lambda q: rrf_fuse([_rank_list(outputs, n, q) for n in ["tfidf_word", "bm25", "tfidf_bigram", "lsa_semantic"]], k=60),
        "Imbal: 3lex+1lsa Dec":  lambda q: decorrelated_rrf([_rank_list(outputs, n, q) for n in ["tfidf_word", "bm25", "tfidf_bigram", "lsa_semantic"]], k=60, gamma=2.0),
    }

    print("\n  Fusion Methods (All 5 retrievers, except last two = 3 lexical + 1 LSA):")
    print(f"  {'Method':<24} {'MAP':>7} {'nDCG@10':>8} {'R@10':>7} | {'exact':>7} {'morph':>7} {'syn':>7} {'hard':>7}")
    fusion_res = {}
    ap_vectors = {}
    for mname, fn in methods.items():
        aps = [average_precision(fn(q), gt[q]) for q in qids]
        ndcgs = [ndcg_at_k(fn(q), gt[q], 10) for q in qids]
        recs = [recall_at_k(fn(q), gt[q], 10) for q in qids]
        ap_vectors[mname] = aps
        by_reg = {
            reg: float(np.mean([average_precision(fn(q), gt[q]) for q in qids if regime[q] == reg]))
            for reg in ("exact", "morph", "synonym", "hard_neg")
        }
        fusion_res[mname] = {"map": float(np.mean(aps)), "ndcg10": float(np.mean(ndcgs)), "r10": float(np.mean(recs)), "by_regime": by_reg}
        print(f"  {mname:<24} {np.mean(aps):>7.4f} {np.mean(ndcgs):>8.4f} {np.mean(recs):>7.4f} | {by_reg['exact']:>7.4f} {by_reg['morph']:>7.4f} {by_reg['synonym']:>7.4f} {by_reg['hard_neg']:>7.4f}")

    # Statistical significance vs Std RRF (k=60)
    print("\n  Paired bootstrap vs Std RRF (k=60):")
    base = ap_vectors["Std RRF (k=60)"]
    sig = {}
    for mname in ("Decorr-RRF (γ=1)", "Decorr-RRF (γ=2)", "Agree-Adaptive k(q)", "Std RRF (k=10)", "Min-Max CombSUM", "Z-Score CombSUM", "DBSF (mu±3sd)"):
        diff, lo, hi, p = paired_bootstrap_pvalue(ap_vectors[mname], base)
        sig[mname] = {"diff": diff, "ci": [lo, hi], "p": p}
        print(f"    {mname:<22}: ΔMAP={diff:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}")

    # Also plot text corpus regime comparison
    plot_methods = ["tfidf_word", "tfidf_char", "lsa_semantic", "Std RRF (k=60)", "Decorr-RRF (γ=2)", "Z-Score CombSUM"]
    regimes = ["exact", "morph", "synonym", "hard_neg"]
    x = np.arange(len(regimes))
    width = 0.13
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for idx, pm in enumerate(plot_methods):
        vals = [indiv[pm]["by_regime"][r] if pm in indiv else fusion_res[pm]["by_regime"][r] for r in regimes]
        ax.bar(x + (idx - len(plot_methods) / 2 + 0.5) * width, vals, width, label=pm)
    ax.set_xticks(x)
    ax.set_xticklabels(regimes)
    ax.set_ylabel("MAP")
    ax.set_title("Multi-Domain Text Benchmark: Performance by Query Regime")
    ax.legend(ncol=3, fontsize=8, loc="lower left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "exp6_text_regimes.png"), dpi=150)
    plt.close(fig)

    return {
        "indiv": indiv,
        "corr_matrix": corr_mat.tolist(),
        "names": names,
        "decorr_weights_g1": w_dec1.tolist(),
        "decorr_weights_g2": w_dec2.tolist(),
        "fusion": fusion_res,
        "sig_vs_rrf60": sig,
    }


def main():
    all_results = {}
    all_results["exp1"] = exp1_phase_diagram()
    all_results["exp2"] = exp2_k_inversion()
    all_results["exp3"] = exp3_truncation()
    all_results["exp4"] = exp4_asymmetric_curvature()
    all_results["exp5"] = exp5_correlated_majority()
    all_results["exp6"] = exp6_text_corpus()

    out_path = os.path.join(RESULTS_DIR, "all_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved all results and figures to {RESULTS_DIR}")


if __name__ == "__main__":
    main()

