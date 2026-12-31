"""Local V6 development only. Run from experiments with single-threaded BLAS."""
import csv
import json
import platform
import sys
from importlib.metadata import version
from itertools import combinations

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from v6_retrieval import ROOT, SPLITS, NAMES, cache, digest, load
from v6_actions import FEATURES, draws, pair_rows, prepare

OUT = ROOT / "results" / "v6-development"
MODELS = {"Q": 2, "QO": 3, "QO+": 6}


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def generate(name):
    docs, queries, rel, info = load(name)
    ranks = cache(name, docs, queries, info)
    prepared = prepare(docs, queries, rel, ranks)
    support = draws(name, info["support"])
    info["draws"] = [[info["support"][j] for j in row] for row in support]
    info["judgments"] = {q: [len(rel[q]), sum(v > 0 for v in rel[q].values())] for q in queries}
    rows = []
    for pair in combinations(NAMES, 2):
        print(name, pair, flush=True)
        rows.extend(pair_rows(pair, ranks, prepared, support, info, rel))
    if len(rows) != 1500:
        raise ValueError("incomplete development collection")
    path = OUT / (name + ".csv")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    info["rows_sha256"] = digest(path)
    info["source"] = sources()
    save(name + ".json", info)


def fit(x, y):
    mean, scale = x.mean(0), x.std(0)
    active = np.ptp(x, axis=0) > 0
    scale[~active] = 0
    z = (x[:, active] - mean[active])/scale[active]
    design = np.column_stack([np.ones(len(x)), z])
    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=1e-12)
    coef = np.zeros(len(mean))
    coef[active] = beta[1:]
    raw = np.divide(coef, scale, out=np.zeros_like(coef), where=active)
    return dict(features=FEATURES[:len(mean)], mean=mean.tolist(), scale=scale.tolist(),
                minimum=x.min(0).tolist(), maximum=x.max(0).tolist(), rank=int(rank),
                intercept=float(beta[0]), coefficients=coef.tolist(),
                raw_coefficients=raw.tolist(), raw_intercept=float(beta[0]-mean@raw))


def predict(model, x):
    scale = np.array(model["scale"])
    z = np.divide(x-model["mean"], scale, out=np.zeros_like(x), where=scale > 0)
    pred = model["intercept"] + z @ model["coefficients"]
    outside = (x < model["minimum"]) | (x > model["maximum"])
    return pred, outside


def diagnose(x, e, r, hold):
    y = r-e
    result = dict(E=e[hold].mean(), R=r[hold].mean(), oracle=np.maximum(e, r)[hold].mean(),
                  rows=int(hold.sum()), models={})
    for key, width in MODELS.items():
        model = fit(x[~hold, :width], y[~hold])
        pred, outside = predict(model, x[hold, :width])
        utility = np.where(pred > 0, r[hold], e[hold]).mean()
        result["models"][key] = dict(fit=model, mean_prediction=pred.mean(),
            mae=abs(pred-y[hold]).mean(), R_rate=(pred > 0).mean(), utility=utility,
            regret=result["oracle"]-utility, outside_rows=int(outside.any(1).sum()),
            outside_by_feature=outside.sum(0).tolist())
    qo = result["models"]["QO"]["utility"]
    result["headroom"] = result["oracle"]-qo
    result["increment"] = result["models"]["QO+"]["utility"]-qo
    return result


def sources():
    return {p.name: digest(p) for p in [ROOT / n for n in
            ("v6_actions.py", "v6_retrieval.py", "v6_development.py", "beir_loader.py")]}


def summarize():
    rows, groups = [], []
    for name in SPLITS:
        path = OUT / (name + ".csv")
        audit = json.loads((OUT / (name + ".json")).read_text())
        if audit["source"] != sources() or audit["rows_sha256"] != digest(path):
            raise ValueError("stale development run")
        with path.open() as f:
            block = list(csv.DictReader(f))
        rows.extend(block)
        groups.extend([name]*len(block))
    x = np.array([[float(row[k]) for k in FEATURES] for row in rows])
    e, r = [np.array([float(row[k]) for row in rows]) for k in ("E", "R")]
    folds = {name: diagnose(x, e, r, np.array(groups) == name) for name in SPLITS}
    stability = {}
    for key in MODELS:
        coefs = np.array([f["models"][key]["fit"]["raw_coefficients"] for f in folds.values()])
        stability[key] = {feat: dict(low=v.min(), high=v.max(), signs=np.sign(v).tolist())
                          for feat, v in zip(FEATURES, coefs.T)}
    save("diagnostics.json", dict(folds=folds, stability=stability))
    save("selectors.json", {key: fit(x[:, :width], r-e) for key, width in MODELS.items()})
    save("manifest.json", dict(source=sources(), protocol=digest(ROOT.parent/"V6_PROTOCOL.md"),
         addendum=digest(ROOT.parent/"V6_ADDENDUM.md"), python=sys.version,
         platform=platform.platform(), hardware="CPU only", libraries=threadpool_info(),
         seeds=dict(lsa=42, arguana=42, draws="SHA-256 v6.1 indices 0..99"),
         packages={key: version(key) for key in ("numpy", "scipy", "scikit-learn", "rank-bm25",
                                                  "pytrec-eval-terrier", "threadpoolctl")},
         outputs={p.name: digest(p) for p in sorted(OUT.iterdir()) if p.suffix in (".json", ".csv")
                  and p.name != "manifest.json"}))


if __name__ == "__main__":
    if digest(ROOT.parent/"V6_PROTOCOL.md") != (ROOT.parent/"V6_PROTOCOL.sha256").read_text().split()[0]:
        raise ValueError("protocol digest mismatch")
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        for collection in SPLITS:
            generate(collection)
        summarize()
