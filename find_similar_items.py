import pickle
from sentence_transformers import SentenceTransformer
import numpy as np
import pandas as pd
import time
from tqdm import tqdm
import os

# Input arguments 
input_data_path = "./raw_data"
output_data_path = "dense_vectors"
model_name = "all-MiniLM-L6-v2"
model_id = "MiniLM"

model_dir_path = f"{output_data_path}/{model_id}"

file_names = ["laptops.txt", "cases.txt", "cellphones.txt"]

# search for top k similar items
top_k = 10

# Model loading

model = SentenceTransformer(model_name)

# Generating similar items for each file

for file_name in file_names:

    output_similar_items = f"output/{file_name}"
    
    print(f"{model_id}-{file_name}")

    if os.path.exists(output_similar_items):
        print(f"Embedding already computed for {file_name}, skipping...")
        continue

    # Data loading 
    file_path = f"{input_data_path}/{file_name}"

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

    embed_vector_database = f"{model_dir_path}/{file_name}.pkl"
    file_path = f"{input_data_path}/{file_name}"

    with open(embed_vector_database, "rb") as f:
        index = pickle.load(f)

    embeddings = index["embeddings"]
    all_scores = model.similarity(embeddings, embeddings).numpy()

    results_lines = []
    for i in tqdm(range(len(index["ids"])), desc="Finding matches"):
        scores = all_scores[i]
        top_idx = np.argsort(scores)[::-1][1:top_k+1]

        query_title = items[index["ids"][i]]
        for j in top_idx:
            item_id = index["ids"][j]
            score = float(scores[j])
            results_lines.append(f"{query_title}\t{items[item_id]}\t{score:.4f}")

    if not os.path.exists("output"):
        os.makedirs("output")

    with open(output_similar_items, "w", encoding="utf-8") as f:
        f.write("\n".join(results_lines))
