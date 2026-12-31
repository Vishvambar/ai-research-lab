"""Generate development responses. Evaluation grades never enter action selection."""
import hashlib
from itertools import product

import numpy as np
import pytrec_eval

K = (1, 5, 10, 20, 60)
OFFSETS = tuple(product(K, repeat=2))
WEIGHTS = sorted(range(1, 10), key=lambda i: (abs(i-5), i))
DISCOUNT = 1 / np.log2(np.arange(2, 12))
FEATURES = ("quality", "quality_gap", "jaccard", "p3_gap", "exclusive", "crossover")


def draws(name, train):
    def sample(i):
        def key(j):
            q = train[j]
            return hashlib.sha256(f"v6.1|{name}|{i}|{q}".encode()).digest(), q
        return sorted(range(len(train)), key=key)[:10]
    return np.array([sample(i) for i in range(100)])


def features(a, b, ga, gb, ideal, support):
    u = (ga[:, :10] @ DISCOUNT) / ideal
    v = (gb[:, :10] @ DISCOUNT) / ideal
    overlap = np.array([len(set(x[:10]) & set(y[:10])) for x, y in zip(a, b)])
    ca, cb = [(g[:, :10] > 0).cumsum(axis=1) for g in (ga, gb)]
    diff = (ca-cb)[support].mean(axis=1)
    depth = diff[:, [0, 2, 4, 9]]
    cross = np.maximum(0, np.minimum(depth.max(axis=1), -depth.min(axis=1)))
    exclusive = (ca[:, 9] > 0) ^ (cb[:, 9] > 0)
    return np.column_stack([
        ((u+v)/2)[support].mean(axis=1),
        abs((u-v)[support].mean(axis=1)),
        (overlap/(20-overlap))[support].mean(axis=1),
        abs(diff[:, 2])/3,
        exclusive[support].mean(axis=1), cross])


def encode(a, b, ga, gb, id_order):
    # An unshared document below rank 10 is dominated by ten earlier
    # documents in its own list for every interior weight. Keep all shared hits.
    rows = []
    for x, y, gx, gy in zip(a, b, ga, gb):
        left = {d: i for i, d in enumerate(x, 1)}
        right = {d: i for i, d in enumerate(y, 1)}
        keep = set(x[:10]) | set(y[:10]) | (left.keys() & right.keys())
        row = []
        for d in sorted(keep, key=id_order.__getitem__):
            i, j = left.get(d, 0), right.get(d, 0)
            row.append((d, i, j, gx[i-1] if i else gy[j-1]))
        rows.append(row)
    mat = np.zeros((len(rows), max(map(len, rows)), 4), dtype=np.int32)
    for i, row in enumerate(rows):
        mat[i, :len(row)] = row
    return mat.transpose(2, 0, 1)


def score(encoded, ideal, offsets, weights):
    docs, r, s, gain = encoded
    k, l = offsets
    a = np.where(r, (k+1)/(k+r), 0)
    b = np.where(s, (l+1)/(l+s), 0)
    results = []
    for i in weights:
        scores = np.round((i/10)*a + ((10-i)/10)*b, 12)
        idx = np.argsort(-scores, axis=1, kind="stable")[:, :10]
        results.append(np.take_along_axis(gain, idx, axis=1) @ DISCOUNT / ideal)
    return np.asarray(results)


def choose(values):
    means = np.round(values, 12)
    best = means.argmax(axis=0)
    ties = (means == means.max(axis=0)).sum(axis=0)
    return best, ties


def tune(encoded, ideal, support):
    # Only support rows are passed in. Index zero of WEIGHTS is equal peaks.
    grid = np.array([score(encoded, ideal, ks, [5])[0][support].mean(axis=1)
                     for ks in OFFSETS])
    offsets, kties = choose(grid)
    weights = np.empty_like(offsets)
    pties = np.empty_like(offsets)
    for k in np.unique(offsets):
        take = offsets == k
        idx, inv = np.unique(support[take], return_inverse=True)
        vals = score(encoded[:, idx], ideal[idx], OFFSETS[k], WEIGHTS)
        means = vals[:, inv.reshape(-1, 10)].mean(axis=2)
        weights[take], pties[take] = choose(means)
        if not np.allclose(means[0], grid[k, take], rtol=0, atol=1e-12):
            raise ValueError("E missing from relaxed search")
    return offsets, weights, kties, pties


def verify(qids, rel, rankings, ids, expected):
    run = {q: {ids[d]: float(10-j) for j, d in enumerate(row[:10])}
           for q, row in zip(qids, rankings, strict=True)}
    qrels = {q: rel[q] or {"__empty__": 0} for q in qids}
    ref = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut_10"}).evaluate(run)
    actual = [ref[q]["ndcg_cut_10"] for q in qids]
    np.testing.assert_allclose(expected, actual, rtol=0, atol=1e-8)


def prepare(docs, queries, rel, ranks):
    ids = [d for d, _ in docs]
    id_order = np.argsort(np.argsort(ids))
    ideal = np.array([sum(g*w for g, w in zip(sorted(rel[q].values(), reverse=True), DISCOUNT))
                      or 1.0 for q in queries])
    gains = {}
    for name, rows in ranks.items():
        if rows.shape != (len(queries), 100):
            raise ValueError("unreplenished lists")
        for q, row in zip(queries, rows):
            if len(set(row)) != 100 or any(ids[d] == q for d in row):
                raise ValueError("duplicate or self match")
        gains[name] = np.array([[rel[q].get(ids[d], 0) for d in row]
                                for q, row in zip(queries, rows)])
        verify(queries, rel, rows, ids, gains[name][:, :10] @ DISCOUNT / ideal)
    return ids, id_order, ideal, gains


def pair_rows(pair, ranks, prepared, support, info, rel):
    ids, order, ideal, gains = prepared
    a, b = (ranks[m] for m in pair)
    ga, gb = (gains[m] for m in pair)
    n = len(info["support"])
    x = features(a[:n], b[:n], ga[:n], gb[:n], ideal[:n], support)
    enc = encode(a, b, ga, gb, order)
    ks, ws, kties, pties = tune(enc[:, :n], ideal[:n], support)
    e, r = np.zeros(len(ks)), np.zeros(len(ks))
    for k in np.unique(ks):
        take = ks == k
        used = np.unique(np.r_[0, ws[take]])
        metrics = score(enc[:, n:], ideal[n:], OFFSETS[k], [WEIGHTS[j] for j in used])
        means = metrics.mean(axis=1)
        e[take], r[take] = means[0], means[np.searchsorted(used, ws[take])]
        # Rebuild the full union independently for one evaluation query per setting.
        q = info["evaluation"][0]
        for j, value in zip(used, metrics[:, 0]):
            p = WEIGHTS[j]
            votes = {}
            for row, offset, w in zip((a[n], b[n]), OFFSETS[k], (p, 10-p)):
                for pos, d in enumerate(row, 1):
                    votes[d] = votes.get(d, 0) + (w/10)*((offset+1)/(offset+pos))
            ranked = sorted(votes, key=lambda d: (-np.round(votes[d], 12), ids[d]))
            verify([q], rel, [ranked], ids, [value])
    for i in range(len(ks)):
        yield dict(pair="+".join(pair), draw=i, **dict(zip(FEATURES, x[i])),
                   k1=OFFSETS[ks[i]][0], k2=OFFSETS[ks[i]][1], p_index=WEIGHTS[ws[i]],
                   offset_ties=int(kties[i]), weight_ties=int(pties[i]),
                   E=e[i], R=r[i], response=r[i]-e[i])
