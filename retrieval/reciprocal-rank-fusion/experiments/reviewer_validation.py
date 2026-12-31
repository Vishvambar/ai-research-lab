"""
Comprehensive Reviewer-Response Validation Suite.

Addresses every major critique from peer review:
  1. Real public BEIR benchmark validation: SciFact and NFCorpus (top-100 lists).
  2. Exact missing baseline: 3-parameter Generalized RRF-CC (Bruch et al., TOIS 2023).
  3. Voting-mass isolation: Mass-Normalized AC-RRF (MV-AC-RRF) vs PN-AC-RRF vs Unnorm AC-RRF.
  4. Sample-efficiency / limited-supervision curve: n_train in {5, 10, 25, 50, 100}
     over 20 independent random train/test splits (zero test leakage).
  5. Matched Decorrelation-RRF ablation: Decorr-RRF(k=10, gamma) vs Std-RRF(k=10)
     and gamma sweep {0.5, 1.0, 1.5, 2.0} across SciFact, NFCorpus, and synthetic.
  6. Rigorous statistical reporting: 10,000-rep paired bootstrap with Phipson-Smyth
     +1 floor and Holm-Bonferroni multiple-comparison correction.
"""

import json
import os
import time
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from beir_loader import compute_beir_retrievers, load_beir_dataset
from bench_data import build_text_benchmark, compute_text_retriever_outputs, simulate_rankings
from fusion_methods import (
    asymmetric_curvature_rrf,
    average_precision,
    holm_bonferroni,
    inverse_redundancy_weights,
    mass_normalized_ac_rrf,
    mrr_score,
    ndcg_at_k,
    paired_bootstrap_pvalue,
    pairwise_correlation_matrix,
    rrf_cc_fuse,
    rrf_fuse,
    rrf_voting_mass,
    score_fuse_zscore,
)

BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# Fast vectorized lookup helpers for precomputing scores across parameter grids
def _precompute_pair_metric(qids, r1_dict, r2_dict, qrels, method_fn, metric="ndcg10"):
    vals = np.empty(len(qids), dtype=np.float32)
    for i, q in enumerate(qids):
        fused = method_fn(r1_dict[q], r2_dict[q])
        if metric == "ndcg10":
            vals[i] = ndcg_at_k(fused, qrels[q], 10)
        elif metric == "map":
            vals[i] = average_precision(fused, qrels[q])
        else:
            vals[i] = mrr_score(fused, qrels[q])
    return vals


def _sample_efficiency_experiment(
    label,
    r1_scored,
    r2_scored,
    qrels,
    metric="ndcg10",
    budgets=(5, 10, 25, 50, 100),
    n_splits=20,
    seed=42,
    top_c=100,
):
    """
    Precomputes per-query metric vectors for EVERY candidate hyperparameter config
    of all 9 methods, then runs `n_splits` leak-free train/test splits for each
    training budget `n_train`. This is 100% mathematically equivalent to tuning on
    train and evaluating on test, while running ~50x faster!
    """
    t0 = time.time()
    qids = sorted(qrels.keys())
    r1_list = {q: [d for d, _ in r1_scored[q][:top_c]] for q in qids}
    r2_list = {q: [d for d, _ in r2_scored[q][:top_c]] for q in qids}

    k_grid = [1, 5, 10, 20, 60]
    alpha_grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    alpha_cc_grid = [0.15, 0.3, 0.5, 0.7, 0.85]  # RRF-CC grid: 5*5*5 = 125 configs

    # Precompute individual baselines
    r1_vals = np.array([
        ndcg_at_k(r1_list[q], qrels[q], 10) if metric == "ndcg10" else average_precision(r1_list[q], qrels[q])
        for q in qids
    ], dtype=np.float32)
    r2_vals = np.array([
        ndcg_at_k(r2_list[q], qrels[q], 10) if metric == "ndcg10" else average_precision(r2_list[q], qrels[q])
        for q in qids
    ], dtype=np.float32)

    grids = {}

    # 0-param: Std RRF (k=60)
    grids["Std RRF (k=60)"] = np.vstack([
        _precompute_pair_metric(qids, r1_list, r2_list, qrels, lambda a, b: rrf_fuse([a, b], k=60), metric)
    ])

    # 1-param: Tuned RRF (k)
    grids["Tuned RRF (k)"] = np.vstack([
        _precompute_pair_metric(qids, r1_list, r2_list, qrels, lambda a, b, kk=k: rrf_fuse([a, b], k=kk), metric)
        for k in k_grid
    ])

    # 1-param: WRRF fixed k=60 (alpha)
    grids["WRRF k=60 (α)"] = np.vstack([
        _precompute_pair_metric(qids, r1_list, r2_list, qrels, lambda a, b, al=al: rrf_fuse([a, b], k=60, weights=[al, 1.0 - al]), metric)
        for al in alpha_grid
    ])

    # 2-param: Joint WRRF (alpha, k)
    grids["Joint WRRF (α,k)"] = np.vstack([
        _precompute_pair_metric(qids, r1_list, r2_list, qrels, lambda a, b, al=al, kk=k: rrf_fuse([a, b], k=kk, weights=[al, 1.0 - al]), metric)
        for al in alpha_grid for k in k_grid
    ])

    # 2-param: Unnormalized AC-RRF (k1, k2)
    grids["Unnorm AC-RRF"] = np.vstack([
        _precompute_pair_metric(qids, r1_list, r2_list, qrels, lambda a, b, x=k1, y=k2: asymmetric_curvature_rrf([a, b], [x, y], peak_normalized=False), metric)
        for k1 in k_grid for k2 in k_grid
    ])

    # 2-param: Mass-Normalized MV-AC-RRF (k1, k2)
    grids["Mass-Norm AC-RRF"] = np.vstack([
        _precompute_pair_metric(qids, r1_list, r2_list, qrels, lambda a, b, x=k1, y=k2: mass_normalized_ac_rrf([a, b], [x, y], cutoff=top_c), metric)
        for k1 in k_grid for k2 in k_grid
    ])

    # 2-param: Peak-Normalized PN-AC-RRF (k1, k2)
    grids["PN-AC-RRF (ours)"] = np.vstack([
        _precompute_pair_metric(qids, r1_list, r2_list, qrels, lambda a, b, x=k1, y=k2: asymmetric_curvature_rrf([a, b], [x, y], peak_normalized=True), metric)
        for k1 in k_grid for k2 in k_grid
    ])

    # 3-param: Generalized RRF-CC (alpha, k1, k2) [Bruch et al., TOIS 2023]
    grids["RRF-CC (α,k1,k2)"] = np.vstack([
        _precompute_pair_metric(qids, r1_list, r2_list, qrels, lambda a, b, al=al, x=k1, y=k2: rrf_cc_fuse([a, b], [al, 1.0 - al], [x, y], cutoff=top_c), metric)
        for al in alpha_cc_grid for k1 in k_grid for k2 in k_grid
    ])

    # 1-param: Z-Score CombSUM (alpha) - score-based upper reference
    r1_s_cut = {q: r1_scored[q][:top_c] for q in qids}
    r2_s_cut = {q: r2_scored[q][:top_c] for q in qids}
    grids["Z-Score (raw)"] = np.vstack([
        _precompute_pair_metric(qids, r1_s_cut, r2_s_cut, qrels, lambda a, b, al=al: score_fuse_zscore([a, b], weights=[al, 1.0 - al]), metric)
        for al in alpha_grid
    ])

    # Evaluate across budgets with paired splits
    n_q = len(qids)
    rng = np.random.default_rng(seed)
    valid_budgets = [b for b in budgets if b <= n_q - 20]

    print(f"\n=== {label} (n={n_q} queries, metric={metric.upper()}, {n_splits} splits/budget) ===")
    print(f"  Singles: R1={r1_vals.mean():.4f} | R2={r2_vals.mean():.4f}")
    header = f"  {'Method':<19} {'#p':>2} " + " ".join(f"{'n='+str(b):>8}" for b in valid_budgets) + f" {'oracle':>8}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    param_counts = {
        "Std RRF (k=60)": 0, "Tuned RRF (k)": 1, "WRRF k=60 (α)": 1,
        "Joint WRRF (α,k)": 2, "Unnorm AC-RRF": 2, "Mass-Norm AC-RRF": 2,
        "PN-AC-RRF (ours)": 2, "RRF-CC (α,k1,k2)": 3, "Z-Score (raw)": 1,
    }

    # Pre-generate splits so every method sees identical train/test splits
    splits_by_b = {}
    for b in valid_budgets:
        splits_by_b[b] = []
        for _ in range(n_splits):
            perm = rng.permutation(n_q)
            splits_by_b[b].append((perm[:b], perm[b:]))

    summary = {"singles": {"r1": float(r1_vals.mean()), "r2": float(r2_vals.mean())}, "budgets": valid_budgets, "methods": {}}

    for mname, mat in grids.items():
        means, stds = [], []
        oracle = float(mat.mean(axis=1).max())
        for b in valid_budgets:
            s_list = []
            for tr, te in splits_by_b[b]:
                best_cfg = int(np.argmax(mat[:, tr].mean(axis=1)))
                s_list.append(float(mat[best_cfg, te].mean()))
            means.append(float(np.mean(s_list)))
            stds.append(float(np.std(s_list)))
        summary["methods"][mname] = {
            "params": param_counts[mname],
            "means": means,
            "stds": stds,
            "oracle": oracle,
        }
        row = f"  {mname:<19} {param_counts[mname]:>2} " + " ".join(f"{m:>8.4f}" for m in means) + f" {oracle:>8.4f}"
        print(row)

    # Non-overlapping 5-fold CV for valid query-level paired bootstrap inference
    # (every query appears in the held-out test fold EXACTLY ONCE)
    cv_rng = np.random.default_rng(seed)
    folds = np.array_split(cv_rng.permutation(n_q), 5)
    oof_scores = {}
    for mname, mat in grids.items():
        oof = np.empty(n_q, dtype=float)
        for fi in range(5):
            te = folds[fi]
            tr = np.concatenate([folds[j] for j in range(5) if j != fi])
            best_cfg = int(np.argmax(mat[:, tr].mean(axis=1)))
            oof[te] = mat[best_cfg, te]
        oof_scores[mname] = oof

    pn_oof = oof_scores["PN-AC-RRF (ours)"]
    comps = ["Std RRF (k=60)", "WRRF k=60 (α)", "Joint WRRF (α,k)", "Unnorm AC-RRF", "Mass-Norm AC-RRF", "RRF-CC (α,k1,k2)"]
    raw_ps = []
    comp_stats = {}
    for cm in comps:
        diff, lo, hi, p = paired_bootstrap_pvalue(pn_oof, oof_scores[cm], n_boot=10000, seed=42)
        raw_ps.append(p)
        comp_stats[cm] = {"diff": diff, "ci": [lo, hi], "p_raw": p}
    adj_ps = holm_bonferroni(raw_ps)
    print(f"  5-fold OOF query-level paired bootstrap (n={n_q} unique queries, 10k resamples, Holm-Bonferroni):")
    print(f"    PN-AC-RRF OOF={pn_oof.mean():.4f} | Joint WRRF={oof_scores['Joint WRRF (α,k)'].mean():.4f} | Mass-Norm={oof_scores['Mass-Norm AC-RRF'].mean():.4f} | RRF-CC={oof_scores['RRF-CC (α,k1,k2)'].mean():.4f}")
    for cm, ap in zip(comps, adj_ps):
        st = comp_stats[cm]
        st["p_holm"] = ap
        print(f"    vs {cm:<18}: Δ={st['diff']:+.4f} 95%CI[{st['ci'][0]:+.4f},{st['ci'][1]:+.4f}] p_raw={st['p_raw']:.4f} p_holm={ap:.4f}")
    summary["oof_5fold"] = {m: float(v.mean()) for m, v in oof_scores.items()}
    summary["stats_oof_5fold"] = comp_stats
    print(f"  (elapsed: {time.time() - t0:.1f}s)")
    return summary


def matched_decorrelation_ablation(label, outputs, qrels, metric="ndcg10", top_c=100):
    """Isolates decorrelation effect by comparing Decorr-RRF(k, gamma) against MATCHED Std RRF(k)."""
    qids = sorted(qrels.keys())
    names, corr_mat = pairwise_correlation_matrix(outputs, qids=qids, top_c=top_c, method="spearman")
    print(f"\n=== Matched Decorrelation Ablation: {label} ({len(names)} retrievers, metric={metric.upper()}) ===")
    # Print short correlation summary
    print("  Correlations with bm25:", {n: round(float(corr_mat[names.index("bm25"), i]), 3) for i, n in enumerate(names)} if "bm25" in names else "")
    for gamma in (0.5, 1.0, 1.5, 2.0):
        w = inverse_redundancy_weights(corr_mat, gamma=gamma)
        if gamma in (1.0, 2.0):
            print(f"  Unsupervised weights (γ={gamma}):", {n: round(float(x), 3) for n, x in zip(names, w)})

    def _score_all(fn):
        vals = []
        for q in qids:
            r = fn(q)
            vals.append(ndcg_at_k(r, qrels[q], 10) if metric == "ndcg10" else average_precision(r, qrels[q]))
        return np.array(vals, dtype=float)

    res = {}
    print(f"  {'k':>4} {'Std(k)':>8} {'γ=0.5':>8} {'γ=1.0':>8} {'γ=1.5':>8} {'γ=2.0':>8} {'Δ(1.0)':>8} {'p_holm':>8}")
    p_raws = []
    rows = []
    for k in (5, 10, 20, 60):
        base = _score_all(lambda q, kk=k: rrf_fuse([[d for d, _ in outputs[n][q][:top_c]] for n in names], k=kk))
        g_scores = {}
        for gamma in (0.5, 1.0, 1.5, 2.0):
            w = inverse_redundancy_weights(corr_mat, gamma=gamma)
            g_scores[gamma] = _score_all(lambda q, kk=k, ww=w: rrf_fuse([[d for d, _ in outputs[n][q][:top_c]] for n in names], k=kk, weights=ww))
        diff, lo, hi, p = paired_bootstrap_pvalue(g_scores[1.0], base, n_boot=10000, seed=42)
        p_raws.append(p)
        rows.append((k, float(base.mean()), {g: float(v.mean()) for g, v in g_scores.items()}, diff, lo, hi, p))

    adj_ps = holm_bonferroni(p_raws)
    for (k, bm, gm, diff, lo, hi, p), ap in zip(rows, adj_ps):
        print(f"  {k:>4} {bm:>8.4f} {gm[0.5]:>8.4f} {gm[1.0]:>8.4f} {gm[1.5]:>8.4f} {gm[2.0]:>8.4f} {diff:>+8.4f} {ap:>8.4f}")
        res[str(k)] = {"std": bm, "gammas": gm, "diff_g1": diff, "ci_g1": [lo, hi], "p_raw": p, "p_holm": ap}
    return {"names": names, "corr": corr_mat.tolist(), "by_k": res}


def plot_sample_efficiency(summaries, out_path):
    n = len(summaries)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.5), sharey=False)
    if n == 1:
        axes = [axes]
    style = {
        "Std RRF (k=60)": ("#7f7f7f", ":", "o"),
        "WRRF k=60 (α)": ("#1f77b4", "--", "s"),
        "Joint WRRF (α,k)": ("#ff7f0e", "-", "s"),
        "Mass-Norm AC-RRF": ("#9467bd", "-.", "v"),
        "PN-AC-RRF (ours)": ("#d62728", "-", "^"),
        "RRF-CC (α,k1,k2)": ("#2ca02c", "-", "D"),
    }
    for ax, (title, sm) in zip(axes, summaries.items()):
        bs = sm["budgets"]
        for mname, (col, ls, mk) in style.items():
            if mname in sm["methods"]:
                ax.plot(bs, sm["methods"][mname]["means"], color=col, linestyle=ls, marker=mk, linewidth=1.8, label=mname)
        ax.set_xscale("log")
        ax.set_xticks(bs)
        ax.set_xticklabels([str(b) for b in bs])
        ax.set_xlabel("Training queries (n_train)")
        ax.set_ylabel("Held-out test score")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Sample Efficiency: PN-AC-RRF vs Mass-Norm, Joint WRRF & 3-Param RRF-CC", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    all_out = {}

    # 1. Print exact voting mass table for verification (Review Section 5)
    print("=== Voting Mass Table V(k, C=20) ===")
    for k in (1, 5, 10, 20, 60):
        print(f"  k={k:<3} -> rank-1=1.000, V(k, 20)={rrf_voting_mass(k, 20):.2f}")

    # 2. Controlled Simulator (baseline sanity + sample efficiency)
    rets_sim, gt_sim = simulate_rankings(
        n_queries=600, n_docs=100, n_rel=5,
        signal_strengths=(0.7, 1.5), noise_corr=0.0,
        top_heavy_boost=(3.2, 0.0), seed=42,
    )
    all_out["sim_specialist"] = _sample_efficiency_experiment(
        "Simulator: Specialist+Generalist (MAP)", rets_sim["R0"], rets_sim["R1"], gt_sim, metric="map"
    )

    # 3. Real BEIR benchmarks: SciFact and NFCorpus
    beir_plots = {"Simulator (MAP)": all_out["sim_specialist"]}
    for ds_name in ("scifact", "nfcorpus"):
        ds_path = os.path.join(DATA_DIR, ds_name)
        if not os.path.exists(os.path.join(ds_path, "corpus.jsonl")):
            print(f"\n[SKIP] {ds_name} not found at {ds_path}")
            continue
        corpus, queries, qrels = load_beir_dataset(ds_path, split="test")
        print(f"\nLoaded BEIR {ds_name}: {len(corpus)} docs, {len(queries)} test queries")
        outs = compute_beir_retrievers(corpus, queries, top_c=100, lsa_dim=128, seed=42)

        # Report individual retrievers (nDCG@10, MAP, MRR)
        print(f"  Individual retrievers on {ds_name}:")
        indiv = {}
        for nm, rd in outs.items():
            nd = float(np.mean([ndcg_at_k([d for d, _ in rd[q]], qrels[q], 10) for q in queries]))
            mp = float(np.mean([average_precision([d for d, _ in rd[q]], qrels[q]) for q in queries]))
            mr = float(np.mean([mrr_score([d for d, _ in rd[q]], qrels[q]) for q in queries]))
            indiv[nm] = {"ndcg10": nd, "map": mp, "mrr": mr}
            print(f"    {nm:<14}: nDCG@10={nd:.4f} | MAP={mp:.4f} | MRR={mr:.4f}")
        all_out[f"{ds_name}_indiv"] = indiv

        # Sample efficiency on BM25 + LSA (heterogeneous lexical + semantic)
        sm_lsa = _sample_efficiency_experiment(
            f"{ds_name.upper()}: BM25 + LSA (nDCG@10)", outs["bm25"], outs["lsa_semantic"], qrels, metric="ndcg10"
        )
        all_out[f"{ds_name}_bm25_lsa"] = sm_lsa
        beir_plots[f"{ds_name.upper()} BM25+LSA"] = sm_lsa

        # Sample efficiency on BM25 + Char TF-IDF (lexical + morphological)
        sm_char = _sample_efficiency_experiment(
            f"{ds_name.upper()}: BM25 + Char-TFIDF (nDCG@10)", outs["bm25"], outs["tfidf_char"], qrels, metric="ndcg10"
        )
        all_out[f"{ds_name}_bm25_char"] = sm_char

        # Matched Decorrelation Ablation on all 5 retrievers
        all_out[f"{ds_name}_decorr"] = matched_decorrelation_ablation(
            f"{ds_name.upper()} (all 5)", outs, qrels, metric="ndcg10", top_c=100
        )

    # 4. Matched Decorrelation Ablation on controlled synthetic text corpus
    docs_syn, q_syn, gt_syn, _, _ = build_text_benchmark(seed=42)
    outs_syn = compute_text_retriever_outputs(docs_syn, q_syn)
    all_out["syn_decorr"] = matched_decorrelation_ablation(
        "Controlled Synthetic Text (all 5)", outs_syn, gt_syn, metric="map", top_c=100
    )

    # Plot sample-efficiency comparison
    plot_sample_efficiency(beir_plots, os.path.join(RESULTS_DIR, "reviewer_sample_efficiency.png"))

    out_json = os.path.join(RESULTS_DIR, "reviewer_validation.json")
    with open(out_json, "w") as f:
        json.dump(all_out, f, indent=2)
    print(f"\nSaved {out_json} and reviewer_sample_efficiency.png")


if __name__ == "__main__":
    main()

