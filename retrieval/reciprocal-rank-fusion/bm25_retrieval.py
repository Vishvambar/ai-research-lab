import numpy as np
from rank_bm25 import BM25Okapi


def build_bm25_index(documents, k1=1.5, b=0.75):
    doc_ids = list(documents.keys())
    tokenized_docs = [doc.lower().split() for doc in documents.values()]
    bm25 = BM25Okapi(tokenized_docs, k1=k1, b=b)
    return doc_ids, bm25


def rank_documents(query, doc_ids, bm25):
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    ranked_indices = np.argsort(-scores, kind="stable")
    return [(doc_ids[idx], float(scores[idx])) for idx in ranked_indices]


if __name__ == "__main__":
    from dataset import documents, queries

    doc_ids, bm25 = build_bm25_index(documents)
    query = queries["Q1"]
    results = rank_documents(query, doc_ids, bm25)

    print("Query:", query)
    print("Average Document Length:", bm25.avgdl)

    for rank, (doc_id, score) in enumerate(results, start=1):
        print(rank, doc_id, round(score, 4), documents[doc_id])
