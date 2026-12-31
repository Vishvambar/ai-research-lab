"""CPU retrieval for the three development collections only."""
import csv
import hashlib
import json
import unicodedata
from pathlib import Path
from importlib.metadata import version

import numpy as np
from beir_loader import BM25Okapi, TfidfVectorizer, TruncatedSVD, normalize, _tokenize

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CACHE = DATA / "v6-cache"
SPLITS = {"scifact": "train", "nfcorpus": "dev", "arguana": None}
NAMES = ("bm25", "bm25_short", "tfidf_word", "tfidf_bigram", "tfidf_char", "lsa_semantic")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def load(name):
    split = SPLITS[name]
    base = DATA / name
    files = [base / "corpus.jsonl", base / "queries.jsonl"]
    docs, queries = [], {}
    with files[0].open() as f:
        for obj in map(json.loads, f):
            docs.append((obj["_id"], " ".join((obj.get(k) or "").strip()
                                               for k in ("title", "text")).strip()))
    with files[1].open() as f:
        for obj in map(json.loads, f):
            queries[obj["_id"]] = obj["text"].strip()
    ids = {d for d, _ in docs}
    excluded = []
    rel = {}

    def read(part):
        path = base / "qrels" / (part + ".tsv")
        files.append(path)
        keys = set()
        with path.open() as f:
            for q, d, grade in list_rows(f):
                if name == "arguana" and d not in ids:
                    excluded.append([q, "V5 missing document", d])
                    continue
                if q not in queries or d not in ids:
                    raise ValueError((q, d))
                keys.add(q)
                rel.setdefault(q, {})
                if q != d:
                    rel[q][d] = int(grade)
                else:
                    excluded.append([q, "self judgment"])
        return sorted(keys)

    test = read("test")
    if split:
        train = read(split)
    else:
        order = np.random.default_rng(42).permutation(len(test))
        shuffled = [test[i] for i in order]
        train, test = shuffled[:len(test)//2], shuffled[len(test)//2:]
    seen = set()

    def unique(keys, part):
        kept = []
        for q in sorted(keys):
            text = canonical(queries[q])
            if text in seen:
                excluded.append([q, part + " duplicate text"])
            else:
                kept.append(q)
                seen.add(text)
        return kept

    test = unique(test, "evaluation")
    train = unique(train, "support")
    if set(train) & set(test) or len(train) < 10 or not test:
        raise ValueError("invalid development partition")
    info = dict(excluded=excluded, support=train, evaluation=test,
                inputs={str(p.relative_to(DATA)): digest(p) for p in files})
    return docs, {q: queries[q] for q in train + test}, rel, info


def list_rows(f):
    for row in csv.DictReader(f, delimiter="\t"):
        yield row["query-id"], row["corpus-id"], row["score"]


def top(scores, order, self_index):
    # Stable sort in document ID order, including ties at the cutoff.
    idx = order[np.argsort(-scores[order], kind="stable")]
    return idx[idx != self_index][:100]


def bm_scores(texts, queries, k1, b):
    # Same Okapi arithmetic as V5, restricted to postings for each query term.
    model = BM25Okapi([_tokenize(t) for t in texts], k1=k1, b=b)
    postings = {}
    for i, freq in enumerate(model.doc_freqs):
        for term, count in freq.items():
            postings.setdefault(term, []).append((i, count))
    postings = {t: np.asarray(v).T for t, v in postings.items()}
    norm = k1 * (1 - b + b * np.array(model.doc_len) / model.avgdl)
    for text in queries:
        scores = np.zeros(len(texts))
        for term in _tokenize(text):
            if term in postings:
                idx, tf = postings[term]
                scores[idx] += model.idf[term] * (tf * (k1 + 1) / (tf + norm[idx]))
        yield scores


def matrix_rows(x, q):
    for start in range(0, q.shape[0], 32):
        block = q[start:start+32] @ x.T
        yield from block if isinstance(block, np.ndarray) else block.toarray()


def rankings(docs, queries):
    ids, texts = zip(*docs)
    by_id = {d: i for i, d in enumerate(ids)}
    order = np.array(sorted(range(len(ids)), key=ids.__getitem__))
    for name, k, b in (("bm25", 1.5, .75), ("bm25_short", .6, .4)):
        yield name, bm_scores(texts, queries.values(), k, b), order, by_id
    for name, opts in [
        ("tfidf_word", dict(min_df=2, max_features=30000)),
        ("tfidf_bigram", dict(min_df=2, max_features=40000, ngram_range=(1, 2))),
        ("tfidf_char", dict(min_df=3, max_features=40000, analyzer="char_wb", ngram_range=(3, 5))),
    ]:
        vec = TfidfVectorizer(sublinear_tf=True, **opts)
        x = vec.fit_transform(texts)
        q = vec.transform(list(queries.values()))
        yield name, matrix_rows(x, q), order, by_id
        if name == "tfidf_word":
            svd = TruncatedSVD(n_components=128, random_state=42)
            yield "lsa_semantic", matrix_rows(normalize(svd.fit_transform(x)),
                                               normalize(svd.transform(q))), order, by_id
        del vec, x, q


def cache(name, docs, queries, info):
    CACHE.mkdir(exist_ok=True)
    key = [info["inputs"], digest(Path(__file__)), digest(ROOT / "beir_loader.py"),
           version("rank-bm25"),
           np.__version__, __import__("sklearn").__version__, __import__("scipy").__version__]
    path = CACHE / (name + "-" + hashlib.sha256(json.dumps(key).encode()).hexdigest() + ".npz")
    if not path.exists():
        arrays = {}
        for method, rows, order, mapping in rankings(docs, queries):
            print(name, method, flush=True)
            ranks, values = [], []
            for q, scores in zip(queries, rows, strict=True):
                idx = top(scores, order, mapping.get(q, -1))
                ranks.append(idx)
                values.append(scores[idx])
            arrays[method] = np.asarray(ranks, dtype=np.int32)
            arrays[method + "_scores"] = np.asarray(values)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **arrays)
        tmp.replace(path)
    info["cache"] = [path.name, digest(path)]
    with np.load(path) as f:
        return {m: f[m] for m in NAMES}


if __name__ == "__main__":
    for name in SPLITS:
        docs, queries, _, info = load(name)
        cache(name, docs, queries, info)
