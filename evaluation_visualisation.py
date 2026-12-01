
# Import packages
import numpy as np
import json
import sys
import matplotlib.pyplot as plt
from collections import defaultdict


# Check arguments
if len(sys.argv) != 3:
    print(
        "Usage: uv run python evaluation_visualisation.py "
        "<embedding_prefix> <questions_file>"
    )
    sys.exit(1)


# Load embedding vectors
embeddings = np.load(
    f"{sys.argv[1]}_embeddings.npy"
).astype(np.float32)

print(f"Embeddings loaded with shape {embeddings.shape}")


# Load collection names
with open(
    f"{sys.argv[1]}_sources.json",
    encoding="utf-8"
) as file:
    collections = json.load(file)


# Load questions and their embeddings
with open(sys.argv[2], encoding="utf-8") as file:
    questions = json.load(file)

if not questions:
    print("No questions found.")
    sys.exit(1)

print(
    f"Questions loaded with shape "
    f"({len(questions)}, {len(questions[0]['embedding'])})"
)


# Store results for the collection-level evaluation
results = []


# Evaluate each question
for q in questions:

    question_embedding = np.array(
        q["embedding"]
    ).astype(np.float32)

    # Calculate cosine similarity scores
    scores = embeddings @ question_embedding

    # Sort collections by similarity score, highest first
    nearest_indices = np.argsort(-scores)

    matchedTopCols = set()
    matchedPredicates = set()

    # Find the top collections
    for i in range(embeddings.shape[0]):

        source, predicate = collections[
            nearest_indices[i]
        ].split("__", 1)

        predicate, _ = predicate.split("_", 1)

        matchedTopCols.add(source)
        matchedPredicates.add(predicate)

        # Stop once we have found as many unique collections
        # as there are expected collections
        if len(matchedTopCols) == len(q["ids"]):
            break

    expected = set(q["ids"])

    # Store results for calculating collection-level metrics
    results.append({
        "expected": expected,
        "matched": matchedTopCols
    })

    # Print evaluation results for this question
    print(f"### {q['question']}\n")

    print(
        f"Best matching top collections:\n"
        f"{matchedTopCols}\n"
    )

    print(
        f"Expected top collections:\n"
        f"{expected}\n"
    )

    print(
        f"Match quality: "
        f"{len(matchedTopCols & expected)}/{len(expected)}"
    )

    print(
        f"Matches in predicates:\n"
        f"{matchedPredicates}\n"
    )



# Calculate precision, recall and F1 score for each collection
collection_stats = defaultdict(
    lambda: {
        "tp": 0, # true positives
        "fp": 0, # false positives
        "fn": 0 # false negatives
    }
)


for result in results:

    expected = result["expected"]
    retrieved = result["matched"]

    # Consider all collections that were either expected or retrieved
    for collection in expected | retrieved:

        if collection in expected and collection in retrieved:
            collection_stats[collection]["tp"] += 1

        elif collection in retrieved:
            collection_stats[collection]["fp"] += 1

        else:
            collection_stats[collection]["fn"] += 1


# Calculate metrics
collection_names = []
f1_scores = []
supports = []

print("\n### Collection-level performance\n")

for collection, stats in collection_stats.items():

    tp = stats["tp"]
    fp = stats["fp"]
    fn = stats["fn"]

    precision = (
        tp / (tp + fp)
        if tp + fp > 0 else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0 else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    collection_names.append(collection)
    f1_scores.append(f1)

    # Number of questions in which this collection was expected
    support = tp + fn
    supports.append(support)

    print(f"Collection: {collection}")
    print(f"  Precision: {precision:.3f}")
    print(f"  Recall:    {recall:.3f}")
    print(f"  F1 score:  {f1:.3f}")
    print(f"  Support:   {support}\n")

# Visualise collection-level performance

# ÖAW colour palette
OEAW_BLUE = "#0047BB"
DARK_GREY = "#333333"
MID_GREY = "#999999"
GRID_GREY = "#E5E5E5"


# Sort collections by F1 score
sorted_indices = np.argsort(f1_scores)

collection_names = [
    collection_names[i] for i in sorted_indices
]

f1_scores = [
    f1_scores[i] for i in sorted_indices
]

supports = [
    supports[i] for i in sorted_indices
]


# Create horizontal bar chart
fig, ax = plt.subplots(
    figsize=(12, max(6, len(collection_names) * 0.4))
)

y = np.arange(len(collection_names))

bars = ax.barh(
    y,
    f1_scores,
    color=OEAW_BLUE,
    edgecolor=DARK_GREY,
    linewidth=0.5
)


# Collection names on the y-axis
ax.set_yticks(y)
ax.set_yticklabels(collection_names)


# Add F1 score and support labels
for bar, f1, support in zip(
    bars,
    f1_scores,
    supports
):

    ax.text(
        min(f1 + 0.015, 1.02),
        bar.get_y() + bar.get_height() / 2,
        f"{f1:.2f} (n={support})",
        va="center",
        fontsize=9,
        color=DARK_GREY
    )


# Chart formatting
ax.set_xlim(0, 1.18)

ax.set_xlabel(
    "F1 score",
    color=DARK_GREY
)

ax.set_ylabel(
    "Collections",
    color=DARK_GREY
)

ax.set_title(
    "Retrieval Performance per Collection",
    color=DARK_GREY,
    fontsize=15,
    pad=15
)

ax.grid(
    axis="x",
    linestyle="--",
    color=GRID_GREY,
    alpha=0.8
)

ax.set_axisbelow(True)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color(MID_GREY)
ax.spines["bottom"].set_color(MID_GREY)

ax.tick_params(
    colors=DARK_GREY
)

plt.tight_layout()


# Save chart
plt.savefig(
    "collection_performance.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close()

print(
    "\nCollection performance chart saved as "
    "'collection_performance.png'"
)
