import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf_index(documents):
    doc_ids = list(documents.keys())
    doc_texts = list(documents.values())
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(doc_texts)
    return doc_ids, vectorizer, tfidf_matrix


def rank_documents(query, doc_ids, vectorizer, tfidf_matrix):
    query_vector = vectorizer.transform([query])
    scores = (tfidf_matrix @ query_vector.T).toarray().flatten()
    ranked_indices = np.argsort(-scores, kind="stable")
    return [(doc_ids[idx], float(scores[idx])) for idx in ranked_indices]


if __name__ == "__main__":
    from dataset import documents, queries

    doc_ids, vectorizer, tfidf_matrix = build_tfidf_index(documents)
    query = queries["Q1"]
    results = rank_documents(query, doc_ids, vectorizer, tfidf_matrix)

    print(f"Matrix Shape: {tfidf_matrix.shape}")
    print(f"Vocabulary: {vectorizer.get_feature_names_out()}")
    print("Query:", query)

    for rank, (doc_id, score) in enumerate(results, start=1):
        print(rank, doc_id, round(score, 4), documents[doc_id])
