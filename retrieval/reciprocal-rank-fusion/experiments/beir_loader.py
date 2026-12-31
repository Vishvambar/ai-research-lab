"""
Lightweight loader and retriever runner for BEIR datasets (SciFact, NFCorpus)
using only standard library + numpy + sklearn + rank_bm25 (CPU-only, fast).
"""

import csv
import json
import os
import re
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str):
    return TOKEN_RE.findall(text.lower())


def load_beir_dataset(dataset_dir: str, split: str = "test"):
    """Loads corpus.jsonl, queries.jsonl, and qrels/<split>.tsv."""
    corpus = {}
    with open(os.path.join(dataset_dir, "corpus.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            title = (obj.get("title") or "").strip()
            text = (obj.get("text") or "").strip()
            corpus[obj["_id"]] = f"{title} {text}".strip()

    all_queries = {}
    with open(os.path.join(dataset_dir, "queries.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            all_queries[obj["_id"]] = (obj.get("text") or "").strip()

    qrels = {}
    qrels_path = os.path.join(dataset_dir, "qrels", f"{split}.tsv")
    with open(qrels_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            qid = row["query-id"]
            did = row["corpus-id"]
            score = int(row["score"])
            if score > 0 and did in corpus and qid in all_queries:
                qrels.setdefault(qid, {})[did] = score

    # Keep only queries that have at least 1 relevant doc
    queries = {qid: all_queries[qid] for qid in sorted(qrels.keys())}
    return corpus, queries, qrels


def load_beir_tune_eval_splits(dataset_dir: str, tune_split: str, eval_split: str = "test"):
    """
    Loads disjoint official tuning and evaluation splits, excluding any tuning
    query whose exact normalized text appears in the evaluation split.
    """
    corpus, test_queries, test_qrels = load_beir_dataset(dataset_dir, split=eval_split)
    _, raw_tune_queries, raw_tune_qrels = load_beir_dataset(dataset_dir, split=tune_split)

    test_texts = {t.strip().lower() for t in test_queries.values()}
    tune_queries = {}
    tune_qrels = {}
    excluded = 0
    for qid, qtext in raw_tune_queries.items():
        if qtext.strip().lower() in test_texts:
            excluded += 1
            continue
        tune_queries[qid] = qtext
        tune_qrels[qid] = raw_tune_qrels[qid]

    return corpus, tune_queries, tune_qrels, test_queries, test_qrels, excluded


def compute_beir_retrievers(corpus, queries, top_c: int = 100, lsa_dim: int = 128, seed: int = 42):
    """
    Computes top-`top_c` ranked lists (with scores) for 5 diverse CPU retrievers:
      bm25, tfidf_word, tfidf_bigram, tfidf_char, lsa_semantic
    Returns dict[name] -> dict[qid] -> list[(doc_id, float)]
    """
    doc_ids = list(corpus.keys())
    doc_texts = [corpus[d] for d in doc_ids]
    q_ids = list(queries.keys())
    q_texts = [queries[q] for q in q_ids]

    outputs = {}

    def _top_c_from_matrix(S):
        res = {}
        n_docs = S.shape[1]
        c = min(top_c, n_docs)
        for i, qid in enumerate(q_ids):
            scores = S[i]
            if c < n_docs:
                part = np.argpartition(-scores, c)[:c]
                order = part[np.argsort(-scores[part], kind="stable")]
            else:
                order = np.argsort(-scores, kind="stable")
            res[qid] = [(doc_ids[j], float(scores[j])) for j in order]
        return res

    # 1. Word TF-IDF
    vec_w = TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=30000)
    X_w = vec_w.fit_transform(doc_texts)
    Q_w = vec_w.transform(q_texts)
    outputs["tfidf_word"] = _top_c_from_matrix((Q_w @ X_w.T).toarray())

    # 2. BM25 (standard)
    tok_docs = [_tokenize(t) for t in doc_texts]
    bm25 = BM25Okapi(tok_docs, k1=1.5, b=0.75)
    S_bm25 = np.vstack([bm25.get_scores(_tokenize(q)) for q in q_texts])
    outputs["bm25"] = _top_c_from_matrix(S_bm25)

    # 2b. BM25-short (precision-biased: stronger TF saturation, lower length norm)
    bm25_s = BM25Okapi(tok_docs, k1=0.6, b=0.4)
    S_bm25_s = np.vstack([bm25_s.get_scores(_tokenize(q)) for q in q_texts])
    outputs["bm25_short"] = _top_c_from_matrix(S_bm25_s)

    # 3. Bigram TF-IDF (correlated lexical sibling)
    vec_bg = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=40000)
    X_bg = vec_bg.fit_transform(doc_texts)
    Q_bg = vec_bg.transform(q_texts)
    outputs["tfidf_bigram"] = _top_c_from_matrix((Q_bg @ X_bg.T).toarray())

    # 4. Char n-gram TF-IDF (morphological)
    vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=3, max_features=40000)
    X_c = vec_c.fit_transform(doc_texts)
    Q_c = vec_c.transform(q_texts)
    outputs["tfidf_char"] = _top_c_from_matrix((Q_c @ X_c.T).toarray())

    # 5. LSA / SVD semantic (latent co-occurrence)
    svd = TruncatedSVD(n_components=lsa_dim, random_state=seed)
    X_lsa = normalize(svd.fit_transform(X_w))
    Q_lsa = normalize(svd.transform(Q_w))
    outputs["lsa_semantic"] = _top_c_from_matrix(Q_lsa @ X_lsa.T)

    return outputs

