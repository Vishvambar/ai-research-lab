def reciprocal_rank_fusion(rankings, k=60):
    scores = {}

    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    return sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0]),
    )


if __name__ == "__main__":
    from bm25_retrieval import build_bm25_index, rank_documents as rank_bm25
    from dataset import documents, queries
    from tfidf_retrieval import build_tfidf_index, rank_documents as rank_tfidf

    query = queries["Q1"]
    tfidf_ids, vectorizer, tfidf_matrix = build_tfidf_index(documents)
    bm25_ids, bm25 = build_bm25_index(documents)

    tfidf_ranking = [doc_id for doc_id, _ in rank_tfidf(query, tfidf_ids, vectorizer, tfidf_matrix)]
    bm25_ranking = [doc_id for doc_id, _ in rank_bm25(query, bm25_ids, bm25)]

    results = reciprocal_rank_fusion([tfidf_ranking, bm25_ranking], k=60)

    print("Query:", query)
    for rank, (doc_id, score) in enumerate(results, start=1):
        print(rank, doc_id, round(score, 6), documents[doc_id])
