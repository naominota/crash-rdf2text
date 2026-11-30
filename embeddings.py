
# Import libraries
import os
import json
import requests

# API configuration
API_URL = "https://api.dhinfra.uni-graz.at/v1/embeddings"
API_KEY = os.environ["DHINFRA_API_KEY"]
MODEL = "qwen3-vl-embedding-8b"

# Embedding configuration so it is not too large for the API
MAX_SUBJECTS = 250  # Maximum number of subjects to embed
BATCH_SIZE = 32     # Number of texts per API request


# Send a batch of texts to DHInfra and retrieve embeddings
def get_embeddings(texts):
    response = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {API_KEY}"},
        json={"model": MODEL, "input": texts},
        timeout=120
    )

    response.raise_for_status()
    result = response.json()

    return {
        item["index"]: item["embedding"]
        for item in result["data"]
    }, result["usage"]


# Select input JSON file
input_file = input("JSON file: ")

with open(input_file, encoding="utf-8") as file:
    subjects = json.load(file)

# Select the subjects with the highest triple counts
subjects = sorted(
    subjects,
    key=lambda s: s.get("triple_count", 0),
    reverse=True
)[:MAX_SUBJECTS]

print(f"Selected {len(subjects)} subjects for embedding.")

# Generate embeddings in batches
total_tokens = 0

for start in range(0, len(subjects), BATCH_SIZE):
    batch = subjects[start:start + BATCH_SIZE]
    texts = [subject["text"] for subject in batch]

    embeddings, usage = get_embeddings(texts)

    for i, subject in enumerate(batch):
        subject["embedding"] = embeddings[i]

    total_tokens += usage.get("prompt_tokens", 0)

    print(
        f"Processed {min(start + BATCH_SIZE, len(subjects))}"
        f"/{len(subjects)} subjects."
    )


# Save results
output_file = input_file.replace(".json", "_embeddings.json")

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(subjects, file, ensure_ascii=False, indent=2)

print("\nFinished! Saved here:", output_file)
print("Total prompt tokens:", total_tokens)
