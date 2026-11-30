# Import library
import os
import json
import requests

# API configuration
API_URL = "https://api.dhinfra.uni-graz.at/v1/embeddings" # Send the request here 
API_KEY = os.environ["DHINFRA_API_KEY"] # My authentification key
MODEL = "qwen3-v1-embedding-8b" # Actual model from DHInfra here

# Send list of texts to DHInfra API and get embeddings (generate numerical vector for each one)
def get_embeddings(texts):
    response = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {API_KEY}"},
        json={"model": MODEL, "input": texts}
    )
    response.raise_for_status() # Check if it has succeeded, otherwise raise an error
    result = response.json() # Convert the response to JSON format

    return {item["index"]: item["embedding"] for item in result["data"]}, result["usage"]


input_file = input("JSON file: ") # Input the file here

with open(input_file, encoding="utf-8") as file:
    subjects = json.load(file)

embeddings, usage = get_embeddings([s["text"] for s in subjects])

# Loop through all subjects and add the corresponding embedding to each one
for i, subject in enumerate(subjects):
    subject["embedding"] = embeddings[i]

# Save the updated subjects with embeddings to a new JSON file
output_file = input_file.replace(".json", "_embeddings.json")

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(subjects, file, ensure_ascii=False, indent=2)

print("Finished! Saved here:", output_file)
print("Token usage:", usage)
