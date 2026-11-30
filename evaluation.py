# Import packages
import numpy as np
import json

# Only look at the top N closest collections for each question
N_CLOSEST = 10

# Load embedding vectors
embeddings = np.load("embeddings_v2.npy").astype(np.float32)

# Load collection names
with open("embeddings_v2.json", encoding="utf-8") as file:
    collections = json.load(file)

# Load questions and their embeddings
with open("questions.json", encoding="utf-8") as file:
    questions = json.load(file)

 # For each question, compute similarity scores with all collection embeddings and find the top N closest collections
for q in questions:
    question_embedding = np.array(q["embedding"]).astype(np.float32)
    scores = embeddings @ question_embedding
    nearest_indices = np.argsort(-scores)[0:N_CLOSEST]
    print(f"Question: {q['question']}, best matching collections:")
    for i in range(N_CLOSEST):
        print(f"    {i+1}. {collections[nearest_indices[i]]} (Similarity: {scores[nearest_indices[i]]})")
     
