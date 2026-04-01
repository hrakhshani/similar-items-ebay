# Similarity Search (Minimal Project)

This is a simple Python exercise that finds the top k similar items, given context (query or another product description) inside each category file

## Usage:
	•	Use generate_embedding.py to create the embeddings. You can adjust a different model
	•	Use search.py, give the category file and a context (query or another product description), and it will then return the most similar items. Please run generate_embedding.py before.
	•	Use find_similar_items.py, it will generate the top k similar products for each product inside the same category. Please run generate_embedding.py before.

## Configuration:

    Please use requirement.txt for the exact versions of the used packages.

## Nice to consider
        A validaiton startegy
	•	Test larger models
	•	Save embeddings into Qdrant
	•	Develop a validation method; for now, I see LLM as judge