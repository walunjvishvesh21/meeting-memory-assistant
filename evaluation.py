
import json
import numpy as np
from sentence_transformers import SentenceTransformer

# 1. Load QMSum training data
with open("data/train.jsonl", "r", encoding="utf-8") as file:
    meetings = [json.loads(line) for line in file if line.strip()]

# 2. Select first meeting's first question
meeting = meetings[0]
question_data = meeting["specific_query_list"][0]

query = question_data["query"]
relevant_spans = question_data["relevant_text_span"]
expected_meeting_id = "meeting_1"

# 3. Load transcript chunks
with open("processed/chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

# 4. Load saved embeddings
embeddings = np.load("processed/embeddings.npy")

# 5. Load BGE model
print("Loading BGE model...")
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

# 6. Convert question into embedding
query_embedding = model.encode(
    query,
    normalize_embeddings=True
)

# 7. Filter only Meeting 1 chunks
meeting_1_indices = [
    i for i, chunk in enumerate(chunks)
    if chunk["meeting_id"] == expected_meeting_id
]

meeting_1_embeddings = embeddings[meeting_1_indices]

print("\nTotal chunks in complete dataset:", len(chunks))
print("Total chunks in Meeting 1:", len(meeting_1_indices))

# 8. Search only within Meeting 1
similarities = np.dot(
    meeting_1_embeddings,
    query_embedding
)

top_local_indices = np.argsort(similarities)[::-1][:10]

# Convert filtered positions back to original chunk positions
top_indices = [
    meeting_1_indices[i] for i in top_local_indices
]

# 9. Check whether retrieved chunks overlap ground-truth spans
def is_relevant_chunk(chunk, relevant_spans, expected_meeting_id):

    if chunk["meeting_id"] != expected_meeting_id:
        return False

    chunk_start = chunk["start_entry"]
    chunk_end = chunk["end_entry"]

    for span in relevant_spans:
        span_start = int(span[0]) + 1
        span_end = int(span[1]) + 1

        if chunk_start <= span_end and chunk_end >= span_start:
            return True

    return False


# 10. Display results
print("\nQuestion:", query)
print("Ground-truth spans:", relevant_spans)

print("\nBGE Search - Meeting 1 Only - Top 10 Results:\n")

relevant_count = 0
first_relevant_rank = None

for rank, index in enumerate(top_indices, start=1):

    chunk = chunks[index]

    relevant = is_relevant_chunk(
        chunk,
        relevant_spans,
        expected_meeting_id
    )

    if relevant:
        relevant_count += 1

        if first_relevant_rank is None:
            first_relevant_rank = rank

    print("Rank:", rank)
    print("Meeting:", chunk["meeting_id"])
    print("Entries:", chunk["start_entry"], "-", chunk["end_entry"])
    print("Similarity:", round(float(similarities[top_local_indices[rank - 1]]), 4))
    print("Relevant:", relevant)
    print("Text:", chunk["text"][:300])
    print("-" * 50)

print("\nRelevant chunks in Top 10:", relevant_count)

if first_relevant_rank is not None:
    print("First relevant result rank:", first_relevant_rank)
else:
    print("No relevant result found in Top 10")




# 11. Calculate Recall@5 and Recall@10

def calculate_recall(retrieved_indices, k):

    retrieved_relevant_spans = set()

    for index in retrieved_indices[:k]:
        chunk = chunks[index]

        if is_relevant_chunk(
            chunk,
            relevant_spans,
            expected_meeting_id
        ):
            # Identify which ground-truth spans this chunk overlaps
            for span_number, span in enumerate(relevant_spans):

                span_start = int(span[0]) + 1
                span_end = int(span[1]) + 1

                if (
                    chunk["start_entry"] <= span_end
                    and chunk["end_entry"] >= span_start
                ):
                    retrieved_relevant_spans.add(span_number)

    return len(retrieved_relevant_spans) / len(relevant_spans)


recall_5 = calculate_recall(top_indices, 5)
recall_10 = calculate_recall(top_indices, 10)

print("\nRetrieval Metrics:")
print("Recall@5:", round(recall_5, 4))
print("Recall@10:", round(recall_10, 4))
