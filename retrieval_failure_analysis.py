
import json
import re
import numpy as np
from sentence_transformers import SentenceTransformer

# 1. Load BGE model
print("Loading BGE model...")
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

# 2. Load chunks and embeddings
with open("processed/chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

embeddings = np.load("processed/embeddings.npy")

print(f"Total chunks: {len(chunks)}")
print(f"Embedding shape: {embeddings.shape}")


# 3. Same query rewriting logic as answer_generation.py
def rewrite_query(query):
    query = query.lower()
    query = query.replace("what's", "what is")
    query = query.replace("it's", "it is")
    query = re.sub(r"[^\w\s]", " ", query)

    stopwords = {
        "what", "is", "the", "about", "did", "how",
        "many", "much", "of", "a", "an", "and",
        "to", "for", "in", "on", "was", "were",
        "are", "do", "does", "has", "have", "been",
        "me", "tell", "please", "summarize"
    }

    rewritten = " ".join(
        word for word in query.split()
        if word not in stopwords
    )

    return rewritten if rewritten.strip() else query


# 4. Same Reciprocal Rank Fusion logic
def reciprocal_rank_fusion(rankings, k=60):
    scores = {}

    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            scores[index] = scores.get(index, 0) + 1 / (k + rank)

    return sorted(scores, key=scores.get, reverse=True)


# 5. Find the ground-truth chunk
# QMSum evidence: meeting_1, transcript entries 1-21
def is_target_chunk(chunk):
    return (
        chunk["meeting_id"] == "meeting_1"
        and chunk["start_entry"] <= 21
        and chunk["end_entry"] >= 1
    )


target_indices = [
    i for i, chunk in enumerate(chunks)
    if is_target_chunk(chunk)
]

if not target_indices:
    raise ValueError(
        "Ground-truth chunk meeting_1 entries 1-21 was not found."
    )

print("\nGround-truth chunk(s) found:", len(target_indices))


# 6. Compare Original BGE and Multi-Query BGE
questions = [
    "What was Jeremy wearing?",
    "What is the mike that Jeremy is wearing?",
    "Which type of microphone did Jeremy use?"
]

TOP_K = 10

for question in questions:

    print("\n" + "=" * 75)
    print("QUESTION:", question)
    print("=" * 75)

    rewritten_query = rewrite_query(question)
    print("Rewritten query:", rewritten_query)

    # Original query embedding and ranking
    original_embedding = model.encode(
        question,
        normalize_embeddings=True
    )

    original_scores = np.dot(embeddings, original_embedding)
    original_ranking = np.argsort(original_scores)[::-1][:TOP_K]

    # Rewritten query embedding and ranking
    rewritten_embedding = model.encode(
        rewritten_query,
        normalize_embeddings=True
    )

    rewritten_scores = np.dot(embeddings, rewritten_embedding)
    rewritten_ranking = np.argsort(rewritten_scores)[::-1][:TOP_K]

    # Multi-Query: combine both rankings using RRF
    multi_query_ranking = reciprocal_rank_fusion([
        original_ranking,
        rewritten_ranking
    ])[:TOP_K]

    methods = {
        "ORIGINAL BGE": original_ranking,
        "MULTI-QUERY BGE": multi_query_ranking
    }

    for method_name, ranking in methods.items():

        print(f"\n--- {method_name} ---")

        target_rank = None

        for rank, index in enumerate(ranking, start=1):
            chunk = chunks[index]

            if is_target_chunk(chunk):
                target_rank = rank

            print(
                f"Rank {rank}: {chunk['meeting_id']} | "
                f"Entries {chunk['start_entry']}-"
                f"{chunk['end_entry']}"
            )

        if target_rank:
            print(
                f"\nRESULT: Correct evidence found at Rank {target_rank}"
            )
        else:
            print("\nRESULT: Correct evidence NOT found in Top 10")


print("\n" + "=" * 75)
print("EXPERIMENT COMPLETED")
print("=" * 75)
