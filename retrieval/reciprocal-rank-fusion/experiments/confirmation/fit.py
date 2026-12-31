"""Pure support-only worker. Under isolation stdin contains exactly ten cases per collection."""
import hashlib
import json
import math
import sys
from itertools import product

K = (1, 5, 10, 20, 60)
OFFSETS = list(product(K, repeat=2))
INDEX = sorted(range(11), key=lambda i: (abs(i-5), i))
DISCOUNT = [1/math.log2(i+2) for i in range(10)]


def mean(seq):
    values = list(seq)
    return math.fsum(values)/len(values)


def idcg(rel):
    return math.fsum(w*g for w, g in zip(DISCOUNT, sorted(rel.values(), reverse=True))) or 1.


def utility(ids, rel, ideal):
    return math.fsum(w*rel.get(d, 0) for w, d in zip(DISCOUNT, ids))/ideal


class Case:
    def __init__(self, a, b, rel):
        self.rel, self.ideal = rel, idcg(rel)
        self.lists = [[d for d, _ in row] for row in (a, b)]
        self.docs = sorted(set(self.lists[0]) | set(self.lists[1]))
        self.ranks = [{d: i for i, d in enumerate(row, 1)} for row in self.lists]
        self.scaled = []
        for row in (a, b):
            hi, lo = row[0][1], row[-1][1]
            self.scaled.append({d: (s-lo)/(hi-lo) if hi != lo else 1. for d, s in row})

    def rank(self, config):
        mode, k, l, i, total = config
        if i in (0, total):
            return self.lists[int(i == 0)][:10]
        left, right = i/total, (total-i)/total
        if mode == "score":
            a, b = self.scaled
            votes = [left*a.get(d, 0)+right*b.get(d, 0) for d in self.docs]
        else:
            a, b = self.ranks
            m, n = (1, 1) if mode == "raw" else (k+1, l+1)
            votes = [(left*(m/(k+a[d])) if d in a else 0.) +
                     (right*(n/(l+b[d])) if d in b else 0.) for d in self.docs]
        order = sorted(range(len(votes)), key=lambda j: -round(votes[j], 12))
        return [self.docs[j] for j in order[:10]]

    def value(self, ranking):
        return utility(ranking, self.rel, self.ideal)


def features(cases):
    quality, p3, overlap, exclusive, curves = [], [], [], [], []
    for c in cases:
        a, b = [row[:10] for row in c.lists]
        quality.append((c.value(a), c.value(b)))
        overlap.append(len(set(a)&set(b))/len(set(a)|set(b)))
        def hits(row, j):
            return sum(c.rel.get(d, 0)>0 for d in row[:j])
        exclusive.append(bool(hits(a, 10)) != bool(hits(b, 10)))
        p3.append((hits(a, 3)-hits(b, 3))/3)
        curves.append([hits(a, j)-hits(b, j) for j in (1, 3, 5, 10)])
    diff = list(map(mean, zip(*curves)))
    return dict(quality=mean((a+b)/2 for a, b in quality),
                quality_gap=abs(mean(a-b for a, b in quality)), jaccard=mean(overlap),
                p3_gap=abs(mean(p3)), exclusive=mean(exclusive),
                crossover=max(0, min(max(diff), -min(diff))))


def fit(cases, models, primary=True):
    if len(cases) != 10:
        raise ValueError("ten support cases required")
    choices, cache = {}, {}

    def select(key, grid):
        signatures, means = set(), []
        for config in grid:
            if config not in cache:
                rows = [c.rank(config) for c in cases]
                val = mean(c.value(r) for c, r in zip(cases, rows))
                cache[config] = (round(val, 12), hashlib.sha256(json.dumps(rows).encode()).digest())
            value, signature = cache[config]
            signatures.add(signature)
            means.append(value)
        best = max(means)
        config = grid[means.index(best)]
        choices[key] = dict(config=config, ties=means.count(best), grid=len(grid),
                            distinct_top10=len(signatures), support_mean=best,
                            endpoint=config[3] in (0, config[4]))
        return config

    def grid(offsets, weights, mode="peak", total=10):
        return [(mode, k, l, w, total) for k, l in offsets for w in weights]

    _, k, l, _, _ = select("E", grid(OFFSETS, [5]))
    inside = [i for i in INDEX if 0 < i < 10]
    selected = select("R", grid([(k, l)], inside))
    if choices["R"]["support_mean"] < choices["E"]["support_mean"]:
        raise ValueError("nesting failure")
    actions = {"support_winner": "E" if selected[3] == 5 else "R"}
    if primary:
        hits = [1+sum(c.rel.get(c.lists[j][0], 0)>0 for c in cases) for j in (0, 1)]
        select("best_single", grid([(60, 60)], [10, 0]))
        select("standard", grid([(60, 60)], [5], "raw"))
        select("tuned", grid([(k, k) for k in K], [5], "raw"))
        select("joint", grid([(k, k) for k in K], INDEX, "raw"))
        select("full", grid(OFFSETS, INDEX))
        select("reliability", grid(OFFSETS, [hits[0]], total=sum(hits)))
        select("score", grid([(60, 60)], INDEX, "score"))
        select("fixed_E", grid([(60, 60)], [5]))
        select("fixed_R", grid([(60, 60)], inside))
    x, predictions, outside = features(cases), {}, {}
    for key, model in models.items():
        cols = model["features"]
        pred = model["intercept"] + math.fsum(
            (x[f]-m)/s*w for f, m, s, w in zip(cols, model["mean"], model["scale"],
                                               model["coefficients"]) if s > 0)
        outside[key] = [f for f, lo, hi in zip(cols, model["minimum"], model["maximum"])
                        if not lo <= x[f] <= hi]
        actions[key] = "R" if pred > 0 else "E"
        predictions[key] = pred
    return dict(features=x, choices=choices, actions=actions, predictions=predictions, outside=outside)


def worker(payload):
    result = {}
    for name, inputs in payload["inputs"].items():
        if len(inputs) != 10:
            raise ValueError("support boundary")
        result[name] = {}
        for pair in ("AB", "AC", "BC"):
            cases = [Case(row[pair[0]], row[pair[1]], row["rel"]) for row in inputs]
            result[name][pair] = fit(cases, payload["models"])
    return result


if __name__ == "__main__":
    json.dump(worker(json.load(sys.stdin)), sys.stdout, allow_nan=False)
