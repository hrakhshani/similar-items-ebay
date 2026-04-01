from rank_bm25 import BM25Okapi
import pandas as pd
from itertools import product

file_path = "cellphones.txt"

df_corpus = pd.read_csv(
    file_path,
    sep="\t",
    header=None,
    names=["ItemID", "col1", "col2", "ItemTitle"], 
    encoding="utf-8"
).reset_index(drop=True)


corpus = list(df_corpus["ItemTitle"].unique())

print(len(corpus))

tokenized_corpus = [doc.lower().split() for doc in corpus]

bm25 = BM25Okapi(tokenized_corpus)

query = "iphone 15 max"

def search(query, top_k=10):
    scores = bm25.get_scores(query.lower().split())
    top_indices = scores.argsort()[::-1][:top_k]
    return [(corpus[i], scores[i]) for i in top_indices]

results = search(query)

for doc, score in results:
        print(f"{score:.3f} | {doc}")