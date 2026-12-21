
import json
import numpy as np
import faiss

# Load existing embeddings
embeddings = np.load("processed/embeddings.npy").astype("float32")

# Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)

# Add embeddings
index.add(embeddings)

# Save index
faiss.write_index(index, "processed/meeting_index.faiss")

print("FAISS index created successfully!")
print("Total vectors:", index.ntotal)
print("Dimensions:", index.d)
