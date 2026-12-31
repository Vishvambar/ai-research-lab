from bm25_retrieval import build_bm25_index, rank_documents as rank_bm25
from dataset import documents, ground_truth, queries
from metrics import (
    average_precision,
    mean_average_precision,
    precision_at_k,
    recall_at_k,
)
from rrf import reciprocal_rank_fusion
from tfidf_retrieval import build_tfidf_index, rank_documents as rank_tfidf


def run_evaluation(rrf_k=60):
    tfidf_ids, vectorizer, tfidf_matrix = build_tfidf_index(documents)
    bm25_ids, bm25 = build_bm25_index(documents)

    tfidf_rankings = {}
    bm25_rankings = {}
    rrf_rankings = {}

    for qid, query in queries.items():
        tfidf_res = rank_tfidf(query, tfidf_ids, vectorizer, tfidf_matrix)
        bm25_res = rank_bm25(query, bm25_ids, bm25)

        tfidf_list = [doc_id for doc_id, _ in tfidf_res]
        bm25_list = [doc_id for doc_id, _ in bm25_res]
        rrf_list = [
            doc_id
            for doc_id, _ in reciprocal_rank_fusion([tfidf_list, bm25_list], k=rrf_k)
        ]

        tfidf_rankings[qid] = tfidf_list
        bm25_rankings[qid] = bm25_list
        rrf_rankings[qid] = rrf_list

    return tfidf_rankings, bm25_rankings, rrf_rankings


def print_summary(rrf_k=60, cutoff=3):
    tfidf_rankings, bm25_rankings, rrf_rankings = run_evaluation(rrf_k=rrf_k)

    print(f"Per-query Average Precision (RRF k={rrf_k})")
    print(f"{'Query':<6} {'TF-IDF':>8} {'BM25':>8} {'RRF':>8}  Text")
    print("-" * 64)
    for qid, query in queries.items():
        rel = ground_truth[qid]
        ap_tfidf = average_precision(tfidf_rankings[qid], rel)
        ap_bm25 = average_precision(bm25_rankings[qid], rel)
        ap_rrf = average_precision(rrf_rankings[qid], rel)
        print(f"{qid:<6} {ap_tfidf:>8.4f} {ap_bm25:>8.4f} {ap_rrf:>8.4f}  {query}")

    print("\nOverall Metrics")
    print(f"{'Method':<8} {'MAP':>8} {f'P@{cutoff}':>8} {f'R@{cutoff}':>8}")
    print("-" * 36)
    for name, rankings in [
        ("TF-IDF", tfidf_rankings),
        ("BM25", bm25_rankings),
        ("RRF", rrf_rankings),
    ]:
        map_score = mean_average_precision(rankings, ground_truth)
        p_k = sum(
            precision_at_k(rankings[qid], ground_truth[qid], cutoff)
            for qid in queries
        ) / len(queries)
        r_k = sum(
            recall_at_k(rankings[qid], ground_truth[qid], cutoff)
            for qid in queries
        ) / len(queries)
        print(f"{name:<8} {map_score:>8.4f} {p_k:>8.4f} {r_k:>8.4f}")

    print("\nRRF rank constant sweep (MAP)")
    for k in (1, 10, 30, 60, 100):
        _, _, swept_rrf = run_evaluation(rrf_k=k)
        print(f"  k={k:<3} -> MAP = {mean_average_precision(swept_rrf, ground_truth):.4f}")


if __name__ == "__main__":
    print_summary(rrf_k=60, cutoff=3)

