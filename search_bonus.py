import pickle
from sentence_transformers import SentenceTransformer
import numpy as np
import pandas as pd
import time

# Input arguments 
input_data_path = "./raw_data"
output_data_path = "dense_vectors"
model_name = "all-MiniLM-L6-v2"
model_id = "MiniLM"
file_name = "laptops.txt"
model_dir_path = f"{output_data_path}/{model_id}"
embed_vector_database = f"{model_dir_path}/{file_name}.pkl"
file_path = f"{input_data_path}/{file_name}"

threshold = 0.5 

# Model loading

model = SentenceTransformer(model_name)

# Data loading 

df_corpus = pd.read_csv(
        file_path,
        sep="\t",
        header=None,
        names=["ItemID", "col1", "col2", "ItemTitle"],
        encoding="utf-8"
    ).reset_index(drop=True)

corpus = list(df_corpus["ItemTitle"].unique())

items = {}

for i in range(len(corpus)):
    items[f"{i}"] = corpus[i]

ids = list(items.keys())
texts = list(items.values())


# reterival function
def reterival(query: str, top_k: int = 10) -> list[tuple[str, float]]:
    
    with open(embed_vector_database, "rb") as f:
        index = pickle.load(f)

    query_emb = model.encode([query])
    scores = model.similarity(index["embeddings"], query_emb).squeeze().numpy()
    top_idx = np.argsort(scores)[::-1][:top_k]

    return [(index["ids"][i], float(scores[i])) for i in top_idx]


start_ = time.time()
query = "Lenovo latopp"
#results = reterival("hiking shoes")
results = reterival(query)
#results = reterival("iphone pro max")

end_ = time.time()


latency = (end_ - start_) * 1000


max_score = -np.inf

for item_id, score in results:
    max_score = max(max_score, score)
    print(f"{item_id}: {score:.4f} — {items[item_id]}")


if max_score < threshold:
    print(f"WARNING: RESULTS NOT STABLE, best score is {max_score}")

print(f"Latency is : {latency} ms")