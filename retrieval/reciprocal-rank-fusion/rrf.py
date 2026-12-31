def reciprocal_rank_fusion(rankings, k=60):

    scores = {}

    for ranking in rankings:

        for rank, doc_id in enumerate(ranking, start=1):

            if doc_id not in scores:
                scores[doc_id] = 0.0

            scores[doc_id] += 1 / (k + rank)

    sorted_results = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    return sorted_results


tfidf_ranking = [
    "D1", "D3", "D10", "D13", "D2",
    "D7", "D15", "D6", "D9", "D12",
    "D11", "D14", "D4", "D5", "D8"
]

bm25_ranking = [
    "D1", "D3", "D10", "D13", "D2",
    "D15", "D6", "D7", "D9", "D11",
    "D12", "D14", "D4", "D5", "D8"
]

results = reciprocal_rank_fusion(
    [tfidf_ranking, bm25_ranking]
)

for rank, (doc_id, score) in enumerate(results, start=1):
    print(rank, doc_id, round(score, 6))
    