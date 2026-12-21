
import json
import numpy as np
from sentence_transformers import SentenceTransformer

# 1. Load the embedding model
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

# 2. Load transcript chunks
with open("processed/chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

# 3. Load saved embeddings
embeddings = np.load("processed/embeddings.npy")

# 4. Ask a question
query = "What is an ear-plug microphone?"

# 5. Convert question into an embedding
query_embedding = model.encode(
    query,
    normalize_embeddings=True
)

# 6. Calculate cosine similarity
similarities = np.dot(embeddings, query_embedding)

# 7. Get the top 5 most similar chunks
top_indices = np.argsort(similarities)[::-1][:10]

# 8. Display results
print("\nTop 5 relevant chunks:\n")

for rank, index in enumerate(top_indices, start=1):
    print(f"\nRank: {rank}")
    print(f"Similarity Score: {similarities[index]:.4f}")
    print(f"Meeting ID: {chunks[index]['meeting_id']}")
    print(f"Transcript Entries: {chunks[index]['start_entry']} - {chunks[index]['end_entry']}")
    print(f"Text: {chunks[index]['text'][:500]}")
    print("-" * 60)
