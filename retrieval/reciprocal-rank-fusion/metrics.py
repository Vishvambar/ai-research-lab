def average_precision(ranking, relevant_docs):
    if not relevant_docs:
        return 0.0

    hits = 0
    precision_sum = 0.0

    for rank, doc_id in enumerate(ranking, start=1):
        if doc_id in relevant_docs:
            hits += 1
            precision_sum += hits / rank

    return precision_sum / len(relevant_docs)


def mean_average_precision(rankings_by_query, ground_truth):
    if not rankings_by_query:
        return 0.0

    aps = [
        average_precision(ranking, ground_truth[qid])
        for qid, ranking in rankings_by_query.items()
    ]
    return sum(aps) / len(aps)


def precision_at_k(ranking, relevant_docs, k):
    if k <= 0:
        return 0.0
    top_k = ranking[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_docs)
    return hits / k


def recall_at_k(ranking, relevant_docs, k):
    if not relevant_docs or k <= 0:
        return 0.0
    top_k = ranking[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_docs)
    return hits / len(relevant_docs)
