from sentence_transformers import SentenceTransformer
import numpy as np
import pickle
from tqdm import tqdm
import pandas as pd
import os


# Input arguments 
input_data_path = "./raw_data"
output_data_path = "dense_vectors"
file_names = ["laptops.txt", "cases.txt", "cellphones.txt"]
model_name = "all-MiniLM-L6-v2"
model_id = "MiniLM"
model_dir_path = f"{output_data_path}/{model_id}"

# Model loading

model = SentenceTransformer(model_name)

for file_name in file_names:

    print(f"{model_id}-{file_name}")

    if os.path.exists(f"{model_dir_path}/{file_name}.pkl"):
        print(f"Embedding already computed for {file_name}, skipping...")
        continue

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

    #embeddings = model.encode(texts, show_progress_bar=True, batch_size=16, prompt="Please find the most relavent items to the given user query")

    embeddings = model.encode(texts, show_progress_bar=True, batch_size=16)

    index = {"ids": ids, "embeddings": embeddings}
    
    if not os.path.exists(model_dir_path):
        os.makedirs(model_dir_path)

    with open(f"{model_dir_path}/{file_name}.pkl", "wb") as f:
        pickle.dump(index, f)