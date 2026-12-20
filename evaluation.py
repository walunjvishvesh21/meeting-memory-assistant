
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

# 1. Load QMSum data
with open("data/train.jsonl", "r", encoding="utf-8") as file:
    meetings = [json.loads(line) for line in file if line.strip()]

meeting = meetings[0]
question_data = meeting["specific_query_list"][0]

query = question_data["query"]
relevant_spans = question_data["relevant_text_span"]
expected_meeting_id = "meeting_1"

# 2. Load chunks
with open("processed/chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

# 3. Filter Meeting 1 chunks only
meeting_1_indices = [
    i for i, chunk in enumerate(chunks)
    if chunk["meeting_id"] == expected_meeting_id
]

meeting_1_chunks = [chunks[i] for i in meeting_1_indices]

print("Total chunks in Meeting 1:", len(meeting_1_chunks))
print("\nQuestion:", query)
print("Ground-truth spans:", relevant_spans)


# 4. Check whether a chunk is relevant
def is_relevant_chunk(chunk):

    for span in relevant_spans:
        span_start = int(span[0]) + 1
        span_end = int(span[1]) + 1

        if (
            chunk["start_entry"] <= span_end
            and chunk["end_entry"] >= span_start
        ):
            return True

    return False


# 5. Calculate Recall@5 and Recall@10
def calculate_recall(top_indices, k):

    retrieved_spans = set()

    for index in top_indices[:k]:
        chunk = chunks[index]

        for span_number, span in enumerate(relevant_spans):
            span_start = int(span[0]) + 1
            span_end = int(span[1]) + 1

            if (
                chunk["start_entry"] <= span_end
                and chunk["end_entry"] >= span_start
            ):
                retrieved_spans.add(span_number)

    return len(retrieved_spans) / len(relevant_spans)


# 6. BGE Semantic Search
print("\nLoading BGE model...")
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

embeddings = np.load("processed/embeddings.npy")
meeting_1_embeddings = embeddings[meeting_1_indices]

query_embedding = model.encode(
    query,
    normalize_embeddings=True
)

bge_scores = np.dot(meeting_1_embeddings, query_embedding)

bge_local_indices = np.argsort(bge_scores)[::-1][:10]
bge_top_indices = [
    meeting_1_indices[i] for i in bge_local_indices
]


# 7. BM25 Keyword Search
tokenized_documents = [
    chunk["text"].lower().split()
    for chunk in meeting_1_chunks
]

bm25 = BM25Okapi(tokenized_documents)

tokenized_query = query.lower().split()

bm25_scores = bm25.get_scores(tokenized_query)

bm25_local_indices = np.argsort(bm25_scores)[::-1][:10]
bm25_top_indices = [
    meeting_1_indices[i] for i in bm25_local_indices
]


# 8. Display results and calculate metrics
def evaluate_method(method_name, top_indices, scores):

    print(f"\n{method_name} - Top 10 Results:\n")

    for rank, index in enumerate(top_indices, start=1):

        chunk = chunks[index]
        relevant = is_relevant_chunk(chunk)

        print("Rank:", rank)
        print("Entries:", chunk["start_entry"], "-", chunk["end_entry"])
        print("Score:", round(float(scores[rank - 1]), 4))
        print("Relevant:", relevant)
        print("-" * 50)

    recall_5 = calculate_recall(top_indices, 5)
    recall_10 = calculate_recall(top_indices, 10)

    print(f"\n{method_name} Metrics:")
    print("Recall@5:", round(recall_5, 4))
    print("Recall@10:", round(recall_10, 4))

    return recall_5, recall_10


# 9. Compare BGE and BM25
bge_recall_5, bge_recall_10 = evaluate_method(
    "BGE Semantic Search",
    bge_top_indices,
    bge_scores[bge_local_indices]
)

bm25_recall_5, bm25_recall_10 = evaluate_method(
    "BM25 Keyword Search",
    bm25_top_indices,
    bm25_scores[bm25_local_indices]
)

print("\n========== FINAL COMPARISON ==========")
print("Method          Recall@5     Recall@10")
print("--------------------------------------")
print(f"BGE             {bge_recall_5:.4f}       {bge_recall_10:.4f}")
print(f"BM25            {bm25_recall_5:.4f}       {bm25_recall_10:.4f}")
