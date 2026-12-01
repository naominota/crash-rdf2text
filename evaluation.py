# Import packages
import numpy as np
import json
import sys

# Load embedding vectors
embeddings = np.load(f"{sys.argv[1]}_embeddings.npy").astype(np.float32)
print(f"Embeddings loaded with shape {embeddings.shape}")

# Load collection names
with open(f"{sys.argv[1]}_sources.json", encoding="utf-8") as file:
    collections = json.load(file)

# Load questions and their embeddings
with open(sys.argv[2], encoding="utf-8") as file:
    questions = json.load(file)
print(f"Questions loaded with shape ({len(questions)}, {len(questions[0]['embedding'])})")

# For each question, compute similarity scores with all collection embeddings and find the top N closest collections
for q in questions:
    question_embedding = np.array(q["embedding"]).astype(np.float32)
    scores = embeddings @ question_embedding
    nearest_indices = np.argsort(-scores)
    matchedTopCols = set()
    matchedPredicates = set()
    for i in range(embeddings.shape[0]):
        source, predicate = collections[nearest_indices[i]].split('__')
        predicate, _ = predicate.split('_')
        matchedTopCols.add(source)
        matchedPredicates.add(predicate)
        if len(matchedTopCols) == len(q['id']):
            break

    print(f"### {q['question']}\n")
    print(f"Best matching top collections:\n{matchedTopCols}\n")
    print(f"Expected top collections:\n{q['ids']}\n")
    print(f"Match quality: {len(matchedTopCols & set(q['ids']))}/{len(q['ids'])}")
    print(f"Matches in predicates:\n{matchedPredicates}\n")
     
