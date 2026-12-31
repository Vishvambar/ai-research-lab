from sklearn.feature_extraction.text import  TfidfVectorizer
from dataset import documents, queries

doc_ids = list(documents.keys())
doc_texts = list(documents.values())

vectorizer = TfidfVectorizer()

tfidf_matrix= vectorizer.fit_transform(doc_texts)

print(f"Matrix Shape : {tfidf_matrix.shape}")
print(f"Vocabulary : {vectorizer.get_feature_names_out()}")