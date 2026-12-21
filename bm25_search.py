
import json
from rank_bm25 import BM25Okapi

# 1. Load transcript chunks
with open("processed/chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

# 2. Extract text from all chunks
documents = [chunk["text"] for chunk in chunks]

# 3. Tokenize documents (convert text into words)
tokenized_documents = [
    document.lower().split()
    for document in documents
]

# 4. Create BM25 search model
bm25 = BM25Okapi(tokenized_documents)

# 5. Ask the same question we tested with BGE
query = "Summarize the discussion about releasing meeting data and allowing people to cut things out"

# 6. Tokenize the question
tokenized_query = query.lower().split()

# 7. Calculate BM25 scores
scores = bm25.get_scores(tokenized_query)

# 8. Retrieve Top 10 chunks
top_indices = sorted(
    range(len(scores)),
    key=lambda i: scores[i],
    reverse=True
)[:10]

# 9. Display results
print("\nBM25 Top 10 Results:\n")

for rank, index in enumerate(top_indices, start=1):
    chunk = chunks[index]

    print(f"Rank: {rank}")
    print(f"BM25 Score: {scores[index]:.4f}")
    print(f"Meeting: {chunk['meeting_id']}")
    print(
        f"Entries: {chunk['start_entry']} - "
        f"{chunk['end_entry']}"
    )
    print(f"Text: {chunk['text'][:300]}")
    print("-" * 60)
