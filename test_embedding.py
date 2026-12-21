
import json
import numpy as np
from sentence_transformers import SentenceTransformer

# 1. Load the embedding model
print("Loading BGE-small model...")
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

# 2. Load all transcript chunks
with open("processed/chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("Total chunks:", len(chunks))

# 3. Extract text from every chunk
texts = [chunk["text"] for chunk in chunks]

# 4. Generate embeddings in batches
print("\nGenerating embeddings...")

embeddings = model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# 5. Save embeddings
np.save("processed/embeddings.npy", embeddings)

print("\nEmbeddings generated successfully!")
print("Embedding shape:", embeddings.shape)
print("Total chunks:", len(chunks))
print("Saved to: processed/embeddings.npy")
