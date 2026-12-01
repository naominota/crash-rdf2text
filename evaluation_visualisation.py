
# Import packages
import numpy as np
import json
import matplotlib.pyplot as plt
from collections import defaultdict

# Configuration
N_CLOSEST = 10

# ÖAW colours
OEAW_BLUE = "#0047BB"
DARK_GREY = "#333333"
GRID_GREY = "#E5E5E5"

# Load embeddings
embeddings = np.load("embeddings_v2.npy").astype(np.float32)

# Load collection names
with open("embeddings_v2.json", encoding="utf-8") as file:
    collections = json.load(file)

# Load questions
with open("questions.json", encoding="utf-8") as file:
    questions = json.load(file)

# Store scores for statistics
collection_scores = defaultdict(list)

# Create individual question charts
for q_idx, q in enumerate(questions):

    question_embedding = np.array(
        q["embedding"], dtype=np.float32
    )

    question_embedding /= np.linalg.norm(question_embedding)

    # Calculate cosine similarities
    scores = embeddings @ question_embedding

    # Get top N closest collections
    nearest_indices = np.argsort(-scores)[:N_CLOSEST]

    # Aggregate scores by collection
    question_collection_scores = defaultdict(list)

    for idx in nearest_indices:
        collection = collections[idx]
        score = scores[idx]

        question_collection_scores[collection].append(score)

        # Store for overall statistics
        collection_scores[collection].append(score)

    # Calculate mean and standard deviation per collection
    names = []
    means = []
    std_devs = []

    for collection, collection_values in question_collection_scores.items():

        names.append(collection)
        means.append(np.mean(collection_values))
        std_devs.append(np.std(collection_values))

    # Sort by mean similarity
    order = np.argsort(means)[::-1]

    names = np.array(names)[order]
    means = np.array(means)[order]
    std_devs = np.array(std_devs)[order]

    # Create individual question chart
    fig, ax = plt.subplots(figsize=(14, 7))

    x = np.arange(len(names))

    bars = ax.bar(
        x,
        means,
        color=OEAW_BLUE,
        edgecolor=DARK_GREY,
        linewidth=0.5,
        yerr=std_devs,
        capsize=4,
        error_kw={
            "ecolor": DARK_GREY,
            "elinewidth": 1.2
        }
    )

    # Add mean values above standard deviation bars
    for bar, mean, std in zip(bars, means, std_devs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            mean + std + 0.015,
            f"{mean:.2f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

    ax.set_title(
        f"Mean Cosine Similarity – Question {q_idx + 1}\n"
        f"{q['question']}",
        fontsize=14,
        pad=20
    )

    ax.set_xlabel("Collections", fontsize=12)
    ax.set_ylabel("Mean Cosine Similarity", fontsize=12)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right")

    ax.set_ylim(
        min(0, np.min(means - std_devs) - 0.05),
        min(1.0, np.max(means + std_devs) + 0.10)
    )

    ax.grid(
        axis="y",
        linestyle="--",
        color=GRID_GREY,
        alpha=0.8
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()

    plt.savefig(
        f"question_{q_idx + 1}_similarity.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close()


# Mean and standard deviation per collection 
names = []
means = []
std_devs = []

for collection, scores in collection_scores.items():

    names.append(collection)
    means.append(np.mean(scores))
    std_devs.append(np.std(scores))

# Sort by mean similarity
order = np.argsort(means)[::-1]

names = np.array(names)[order]
means = np.array(means)[order]
std_devs = np.array(std_devs)[order]

# Create overall chart
fig, ax = plt.subplots(figsize=(16, 8))

x = np.arange(len(names))

bars = ax.bar(
    x,
    means,
    color=OEAW_BLUE,
    edgecolor=DARK_GREY,
    linewidth=0.5,
    yerr=std_devs,
    capsize=4,
    error_kw={
        "ecolor": DARK_GREY,
        "elinewidth": 1.2
    }
)

# Add mean values above standard deviation bars
for bar, mean, std in zip(bars, means, std_devs):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        mean + std + 0.015,
        f"{mean:.2f}",
        ha="center",
        va="bottom",
        fontsize=9
    )

ax.set_title(
    "Mean Cosine Similarity per Collection",
    fontsize=16,
    pad=20
)

ax.set_xlabel("Collections", fontsize=12)
ax.set_ylabel("Mean Cosine Similarity", fontsize=12)

ax.set_xticks(x)
ax.set_xticklabels(names, rotation=45, ha="right")

ax.grid(
    axis="y",
    linestyle="--",
    color=GRID_GREY,
    alpha=0.8
)

ax.set_axisbelow(True)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

lower = min(0, np.min(means - std_devs) - 0.05)
upper = min(1.0, np.max(means + std_devs) + 0.10)

ax.set_ylim(lower, upper)

plt.tight_layout()

plt.savefig(
    "collection_similarity_statistics.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()
plt.close()

print("Woohoo all visualisations are there!")
