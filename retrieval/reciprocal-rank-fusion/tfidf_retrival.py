from sklearn.feature_extraction.text import  TfidfVectorizer
from dataset import documents, queries

doc_ids = list(documents.keys())
doc_texts = list(documents.values())

vectorizer = TfidfVectorizer()

tfidf_matrix= vectorizer.fit_transform(doc_texts)

print(f"Matrix Shape : {tfidf_matrix.shape}")
print(f"Vocabulary : {vectorizer.get_feature_names_out()}")



query = "wooden toy for children"

query_vector = vectorizer.transform([query])

similarity_scores = (
    tfidf_matrix @ query_vector.T
).toarray().flatten()

print("Query:", query)
print("Similarity Scores:", similarity_scores)


import numpy as np

ranked_indices = np.argsort(-similarity_scores, kind="stable")

for rank, idx in enumerate(ranked_indices, start=1):
    print(
        rank,
        doc_ids[idx],
        round(similarity_scores[idx], 4),
        doc_texts[idx]
    )