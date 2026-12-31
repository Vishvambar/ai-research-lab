from rank_bm25 import BM25Okapi
from dataset import documents, queries
import numpy as np

doc_ids = list(documents.keys())
doc_texts = list(documents.values())

# Tokenization
tokenized_docs = [
    doc.lower().split()
    for doc in doc_texts
]

# Initialize BM25
bm25 = BM25Okapi(
    tokenized_docs,
    k1=1.5,
    b=0.75
)

# Original query
query = queries["Q1"]

tokenized_query = query.lower().split()

# Calculate relevance scores
scores = bm25.get_scores(tokenized_query)

# Rank documents
ranked_indices = np.argsort(-scores, kind="stable")

print("Query:", query)
print("Average Document Length:", bm25.avgdl)
print("Scores:", scores)

for rank, idx in enumerate(ranked_indices, start=1):
    print(
        rank,
        doc_ids[idx],
        round(scores[idx], 4),
        doc_texts[idx]
    )