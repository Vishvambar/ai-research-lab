"""Custodian only. Primary and post-lock sensitivity are separate invocations."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
import zipfile
import numpy as np
import pytrec_eval

from .archive import gate
from .fit import Case, fit, DISCOUNT
from .lock import PANEL, PAIRS, digest, dump, read, allocation, require
from .prepare import archive, judgments


def audit(c, e, r, counts):
    a, b = c.ranks
    x, y = c.lists[0][0], c.lists[1][0]
    forced = x != y and x not in b and y not in a
    counts["forced"] += int(forced)
    counts["different_grade"] += int(forced and c.rel.get(x, 0) != c.rel.get(y, 0))
    counts["same" if e == r else "order" if set(e) == set(r) else "set"] += 1
    delta = 0.
    for d in sorted(set(e)|set(r)):
        w = (DISCOUNT[r.index(d)] if d in r else 0)-(DISCOUNT[e.index(d)] if d in e else 0)
        value = w*c.rel.get(d, 0)/c.ideal
        key = "shared" if d in a and d in b else "single"
        counts[key+("_leader" if forced and d in (x, y) else "_other")] += value
        delta += value
    require(abs(delta-c.value(r)+c.value(e)) < 1e-10, "DCG attribution failure")


def evaluate_pair(cases, decision, primary=True):
    names = decision["choices"]
    values = defaultdict(list)
    counts = Counter()
    qrels = {q: c.rel or {"__empty__": 0} for q, c in cases.items()}
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut_10"}) if primary else None
    for key, spec in names.items():
        run = {}
        for q, c in cases.items():
            row = c.rank(spec["config"])
            values[key].append(c.value(row))
            if primary:
                run[q] = {d: float(10-i) for i, d in enumerate(row)}
                if key == "R":
                    audit(c, c.rank(names["E"]["config"]), row, counts)
        if primary:
            ref = evaluator.evaluate(run)
            np.testing.assert_allclose(values[key], [ref[q]["ndcg_cut_10"] for q in cases],
                                       atol=1e-8, rtol=0)
    for key, action in decision["actions"].items():
        values[key] = values[action]
        if primary and key != "support_winner":
            values["fixed_"+key] = values["fixed_"+action]
    require(values["support_winner"] == values["R"], "support winner drift")
    return {k: np.asarray(v) for k, v in values.items()}, dict(counts)


def bootstrap(diffs):
    rng = np.random.Generator(np.random.PCG64(6100))
    boot = np.empty(10000)
    for i in range(len(boot)):
        boot[i] = np.mean([d[rng.integers(len(d), size=len(d))].mean() for d in diffs])
    return np.percentile(boot, [2.5, 97.5], method="linear").tolist()


def report(scores, decisions):
    pairs, folds, vectors, design, response = {}, {}, [], [], []
    stats = Counter()
    agreement, wrong = Counter(), defaultdict(list)
    for name in PANEL:
        pairs[name] = {}
        paired = []
        for pair in PAIRS:
            v = scores[name][pair]
            d = decisions[name][pair]
            s = {k: float(a.mean()) for k, a in v.items()}
            s["oracle"] = max(s["R"], s["E"])
            pairs[name][pair] = s
            paired.append(v["QO+"]-v["QO"])
            design.append([d["features"][f] for f in ("quality","quality_gap","jaccard","p3_gap")])
            response.append(s["R"]-s["E"])
            stats["R_equal"] += int(d["choices"]["R"]["config"][3] == 5)
            stats["ties"] += int(s["E"] == s["R"])
            stats["disagree"] += int(d["actions"]["QO"] != d["actions"]["QO+"])
            stats["consequential"] += int(s["QO"] != s["QO+"])
            for key in ("Q", "QO", "QO+"):
                stats[key+"_R"] += int(d["actions"][key] == "R")
                if s["E"] != s["R"]:
                    agreement[key] += int(s[key] == s["oracle"])
                    if s[key] < s["oracle"]:
                        wrong[key].append(s["oracle"]-s[key])
            if d["outside"]["QO+"]:
                stats["outside"] += 1
                stats["outside_"+name] += 1
                stats["outside_"+pair] += 1
        vectors.append(np.mean(paired, axis=0))
        folds[name] = {k: float(np.mean([s[k] for s in pairs[name].values()])) for k in s}
    macro = {k: float(np.mean([s[k] for s in folds.values()])) for k in s}
    diffs = [float(d.mean()) for d in vectors]
    delta = float(np.mean(diffs))
    interval = bootstrap(vectors)
    families = {p: float(np.mean([pairs[n][p]["QO+"]-pairs[n][p]["QO"] for n in PANEL]))
                for p in PAIRS}
    h1 = (delta >= .002 and interval[0] > 0 and sum(x>0 for x in diffs) >= 4
          and min(families.values()) > 0)
    x = np.array(design)
    z = (x-x.mean(0))/np.where(x.std(0)>0, x.std(0), 1)
    z = np.column_stack([np.ones(len(x)), z])
    beta, _, rank, _ = np.linalg.lstsq(z, response, rcond=1e-12)
    identifiable = rank > np.linalg.lstsq(z[:, :-1], response, rcond=1e-12)[2]
    n = 18-stats["ties"]
    for key in ["outside", "ties", "R_equal", "disagree", "consequential",
                *("outside_"+k for k in (*PANEL, *PAIRS))]:
        stats[key] += 0
    policies = {k: dict(R_rate=stats[k+"_R"]/18, agreement=agreement[k]/n if n else None,
                        wrong_loss=float(np.mean(wrong[k])) if wrong[k] else None)
                for k in ("Q", "QO", "QO+")}
    return dict(headroom=macro["oracle"]-macro["QO"], macro=macro, pairs=pairs, collections=folds,
                regret={k: macro["oracle"]-v for k, v in macro.items()}, D=delta, interval=interval,
                family_delta=families, leave_out={k: float(np.mean(np.delete(diffs,i)))
                                                 for i,k in enumerate(PANEL)},
                H1=h1, practical=h1 and all(macro["QO+"]>macro[k] for k in ("E","R","best_single","joint")),
                H2_raw=float(beta[-1]/x.std(0)[-1]) if identifiable else None,
                policies=policies, counts=dict(stats))


def collect(base, name, record):
    path = archive(base, name)
    part = record["partitions"][name]
    require(digest(path) == part["archive"], "wrong archive")
    hits = {m: read(base/"runs"/name/(m+".json")) for m in "ABC"}
    rel = {q: {} for q in sorted(hits["A"])}
    with zipfile.ZipFile(path) as z:
        for q,d,g in judgments(z, name):
            if q in rel and d != q:
                rel[q][d] = int(g)
    require({q: rel[q] for q in part["support"]} == read(base/"support"/name/"labels.json"),
            "support drift")
    return hits, rel


def primary(base, record):
    scores, mechanisms, counts = {}, {}, {}
    out = base/"primary"
    out.mkdir()
    for name in PANEL:
        hits, rel = collect(base, name, record)
        support = set(record["partitions"][name]["support"])
        held = sorted(set(rel)-support)
        counts[name] = {q: [len(r), sum(v>0 for v in r.values())] for q,r in rel.items()}
        scores[name], mechanisms[name] = {}, {}
        for pair in PAIRS:
            cases = {q: Case(hits[pair[0]][q], hits[pair[1]][q], rel[q]) for q in held}
            scores[name][pair], mechanisms[name][pair] = evaluate_pair(cases, record["decisions"][name][pair])
            del cases
        np.savez_compressed(out/(name.replace("/", "-")+".npz"), qids=held,
                            **{p+"_"+k:v for p, group in scores[name].items() for k,v in group.items()})
        del hits
    result = report(scores, record["decisions"])
    dump(out/"report.json", dict(result, mechanisms=mechanisms, judgments=counts))
    dump(base/"primary.lock", dict(decisions=digest(base/"decisions.json"),
                                  files={p.name:digest(p) for p in out.iterdir()}))


def sensitivity(base, record):
    lock = read(base/"primary.lock")
    expected = {name.replace("/", "-")+".npz" for name in PANEL} | {"report.json"}
    require(lock["decisions"] == digest(base/"decisions.json") and set(lock["files"]) == expected
            and all(digest(base/"primary"/p) == v for p,v in lock["files"].items()), "primary lock")
    effects, variances = [], []
    for name in PANEL:
        hits, rel = collect(base, name, record)
        for pair in PAIRS:
            cases = {q: Case(hits[pair[0]][q], hits[pair[1]][q], rel[q]) for q in rel}
            history = defaultdict(list)
            ds = []
            for draw in range(100):
                support = allocation(name, rel, draw)
                decision = (fit([cases[q] for q in support], record["models"], False) if draw
                            else record["decisions"][name][pair])
                configs = [decision["choices"][k]["config"] for k in ("E","R")]
                vals = []
                for q, c in cases.items():
                    if q not in support:
                        er = [c.value(c.rank(config)) for config in configs]
                        history[q].append(er)
                        vals.append(er)
                e, r = np.mean(vals, axis=0)
                ds.append((r-e)*(int(decision["actions"]["QO+"]=="R")-int(decision["actions"]["QO"]=="R")))
            effects.append(ds)
            variances.append(float(np.mean([np.diff(np.var(v, axis=0, ddof=1))[0]
                                            for v in history.values() if len(v)>=2])))
            del cases
        del hits
    dump(base/"sensitivity.json", dict(D=np.mean(effects, axis=0).tolist(),
                                      H3=float(np.mean(variances)), pair_variances=variances))


if __name__ == "__main__":
    base = Path(sys.argv[2])
    {"primary":primary, "sensitivity":sensitivity}[sys.argv[1]](base, gate(base))
