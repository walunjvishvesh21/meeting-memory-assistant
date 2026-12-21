
import json
import re
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi


# 1. Load all QMSum meetings
with open("data/train.jsonl", "r", encoding="utf-8") as file:
    meetings = [json.loads(line) for line in file if line.strip()]


# 2. Load chunks
with open("processed/chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)


# 3. Load saved embeddings
embeddings = np.load("processed/embeddings.npy")


# 4. Load BGE model
print("Loading BGE model...")
model = SentenceTransformer("BAAI/bge-small-en-v1.5")


# 5. Rule-based query rewriting
def rewrite_query(query):
    query = query.lower()

    query = query.replace("what's", "what is")
    query = query.replace("it's", "it is")
    query = query.replace("don't", "do not")
    query = query.replace("didn't", "did not")
    query = query.replace("doesn't", "does not")
    query = query.replace("can't", "cannot")
    query = query.replace("won't", "will not")

    query = re.sub(r"[^\w\s]", " ", query)

    stopwords = {
        "what", "is", "the", "about", "did", "how",
        "many", "much", "of", "a", "an", "and",
        "to", "for", "in", "on", "was", "were",
        "are", "do", "does", "has", "have", "been",
        "me", "tell", "please", "summarize"
    }

    words = query.split()
    rewritten_words = [
        word for word in words if word not in stopwords
    ]

    return " ".join(rewritten_words)


# 6. Calculate Recall
def calculate_recall(top_indices, relevant_spans, meeting_chunks):
    retrieved_spans = set()

    for index in top_indices:
        chunk = meeting_chunks[index]

        for span_number, span in enumerate(relevant_spans):
            # QMSum uses zero-based indices.
            # Our chunk metadata uses one-based indices.
            span_start = int(span[0]) + 1
            span_end = int(span[1]) + 1

            if (
                chunk["start_entry"] <= span_end
                and chunk["end_entry"] >= span_start
            ):
                retrieved_spans.add(span_number)

    if not relevant_spans:
        return 0.0

    return len(retrieved_spans) / len(relevant_spans)


# 7. Reciprocal Rank Fusion
def reciprocal_rank_fusion(rankings, k=60):
    rrf_scores = {}

    for ranking in rankings:
        for rank, chunk_index in enumerate(ranking, start=1):
            if chunk_index not in rrf_scores:
                rrf_scores[chunk_index] = 0.0

            rrf_scores[chunk_index] += 1 / (k + rank)

    fused_ranking = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )

    return fused_ranking


# 8. Store evaluation results

# Original BGE
bge_recall_5 = []
bge_recall_10 = []

# Rewritten BGE
rewritten_bge_recall_5 = []
rewritten_bge_recall_10 = []

# Multi-Query BGE
multi_query_recall_5 = []
multi_query_recall_10 = []

# BM25
bm25_recall_5 = []
bm25_recall_10 = []

# Hybrid: Original BGE + BM25
hybrid_recall_5 = []
hybrid_recall_10 = []

total_questions = 0
skipped_questions = 0
changed_queries = 0

# Store question-wise comparisons
query_comparison = []


# 9. Evaluate all meetings
for meeting_index, meeting in enumerate(meetings):

    meeting_id = f"meeting_{meeting_index + 1}"
    questions = meeting["specific_query_list"]

    meeting_indices = [
        i for i, chunk in enumerate(chunks)
        if chunk["meeting_id"] == meeting_id
    ]

    meeting_chunks = [chunks[i] for i in meeting_indices]
    meeting_embeddings = embeddings[meeting_indices]

    if not meeting_chunks:
        print(f"Skipping {meeting_id}: no chunks found")
        continue

    # Prepare BM25
    tokenized_documents = [
        chunk["text"].lower().split()
        for chunk in meeting_chunks
    ]

    bm25 = BM25Okapi(tokenized_documents)

    print(
        f"\nEvaluating {meeting_id}: "
        f"{len(meeting_chunks)} chunks, {len(questions)} questions"
    )

    # 10. Evaluate each question
    for question_data in questions:

        original_query = question_data["query"]
        rewritten_query = rewrite_query(original_query)

        relevant_spans = question_data.get(
            "relevant_text_span", []
        )

        if not relevant_spans:
            skipped_questions += 1
            continue

        total_questions += 1

        if rewritten_query != original_query:
            changed_queries += 1

        # ---------------------------------
        # A. Original BGE Search
        # ---------------------------------

        original_query_embedding = model.encode(
            original_query,
            normalize_embeddings=True
        )

        original_bge_scores = np.dot(
            meeting_embeddings,
            original_query_embedding
        )

        original_bge_top_indices = np.argsort(
            original_bge_scores
        )[::-1][:10].tolist()

        original_bge_r5 = calculate_recall(
            original_bge_top_indices[:5],
            relevant_spans,
            meeting_chunks
        )

        original_bge_r10 = calculate_recall(
            original_bge_top_indices[:10],
            relevant_spans,
            meeting_chunks
        )

        bge_recall_5.append(original_bge_r5)
        bge_recall_10.append(original_bge_r10)

        # ---------------------------------
        # B. Rewritten BGE Search
        # ---------------------------------

        rewritten_query_embedding = model.encode(
            rewritten_query,
            normalize_embeddings=True
        )

        rewritten_bge_scores = np.dot(
            meeting_embeddings,
            rewritten_query_embedding
        )

        rewritten_bge_top_indices = np.argsort(
            rewritten_bge_scores
        )[::-1][:10].tolist()

        rewritten_bge_r5 = calculate_recall(
            rewritten_bge_top_indices[:5],
            relevant_spans,
            meeting_chunks
        )

        rewritten_bge_r10 = calculate_recall(
            rewritten_bge_top_indices[:10],
            relevant_spans,
            meeting_chunks
        )

        rewritten_bge_recall_5.append(rewritten_bge_r5)
        rewritten_bge_recall_10.append(rewritten_bge_r10)

        # ---------------------------------
        # C. Multi-Query BGE Search
        # ---------------------------------
        # Combine original and rewritten BGE rankings.

        multi_query_top_indices = reciprocal_rank_fusion(
            [
                original_bge_top_indices,
                rewritten_bge_top_indices
            ],
            k=60
        )[:10]

        multi_query_r5 = calculate_recall(
            multi_query_top_indices[:5],
            relevant_spans,
            meeting_chunks
        )

        multi_query_r10 = calculate_recall(
            multi_query_top_indices[:10],
            relevant_spans,
            meeting_chunks
        )

        multi_query_recall_5.append(multi_query_r5)
        multi_query_recall_10.append(multi_query_r10)

        # ---------------------------------
        # D. BM25 Keyword Search
        # ---------------------------------

        tokenized_query = original_query.lower().split()

        bm25_scores = bm25.get_scores(tokenized_query)

        bm25_top_indices = np.argsort(
            bm25_scores
        )[::-1][:10].tolist()

        bm25_r5 = calculate_recall(
            bm25_top_indices[:5],
            relevant_spans,
            meeting_chunks
        )

        bm25_r10 = calculate_recall(
            bm25_top_indices[:10],
            relevant_spans,
            meeting_chunks
        )

        bm25_recall_5.append(bm25_r5)
        bm25_recall_10.append(bm25_r10)

        # ---------------------------------
        # E. Hybrid Search: Original BGE + BM25
        # ---------------------------------

        hybrid_top_indices = reciprocal_rank_fusion(
            [
                original_bge_top_indices,
                bm25_top_indices
            ],
            k=60
        )[:10]

        hybrid_r5 = calculate_recall(
            hybrid_top_indices[:5],
            relevant_spans,
            meeting_chunks
        )

        hybrid_r10 = calculate_recall(
            hybrid_top_indices[:10],
            relevant_spans,
            meeting_chunks
        )

        hybrid_recall_5.append(hybrid_r5)
        hybrid_recall_10.append(hybrid_r10)

        # ---------------------------------
        # F. Store question-wise comparison
        # ---------------------------------

        query_comparison.append({
            "meeting_id": meeting_id,
            "original_query": original_query,
            "rewritten_query": rewritten_query,

            "original_r5": original_bge_r5,
            "original_r10": original_bge_r10,

            "rewritten_r5": rewritten_bge_r5,
            "rewritten_r10": rewritten_bge_r10,

            "multi_query_r5": multi_query_r5,
            "multi_query_r10": multi_query_r10,

            "bm25_r5": bm25_r5,
            "bm25_r10": bm25_r10,

            "hybrid_r5": hybrid_r5,
            "hybrid_r10": hybrid_r10
        })


# 11. Final results
print("\n" + "=" * 65)
print("FINAL RESULTS - ALL MEETINGS")
print("=" * 65)

print("Total meetings:", len(meetings))
print("Total evaluated questions:", total_questions)
print("Skipped questions:", skipped_questions)
print("Queries changed by rewriting:", changed_queries)


print("\n--- ORIGINAL BGE ---")
print("Average Recall@5:", round(np.mean(bge_recall_5), 4))
print("Average Recall@10:", round(np.mean(bge_recall_10), 4))


print("\n--- REWRITTEN BGE ---")
print("Average Recall@5:", round(np.mean(rewritten_bge_recall_5), 4))
print("Average Recall@10:", round(np.mean(rewritten_bge_recall_10), 4))


print("\n--- MULTI-QUERY BGE ---")
print("Average Recall@5:", round(np.mean(multi_query_recall_5), 4))
print("Average Recall@10:", round(np.mean(multi_query_recall_10), 4))


print("\n--- BM25 KEYWORD SEARCH ---")
print("Average Recall@5:", round(np.mean(bm25_recall_5), 4))
print("Average Recall@10:", round(np.mean(bm25_recall_10), 4))


print("\n--- HYBRID SEARCH: ORIGINAL BGE + BM25 ---")
print("Average Recall@5:", round(np.mean(hybrid_recall_5), 4))
print("Average Recall@10:", round(np.mean(hybrid_recall_10), 4))


# 12. Compare Original BGE vs Rewritten BGE
print("\n" + "=" * 65)
print("QUERY REWRITING IMPROVEMENT")
print("=" * 65)

original_r5 = np.mean(bge_recall_5)
rewritten_r5 = np.mean(rewritten_bge_recall_5)

original_r10 = np.mean(bge_recall_10)
rewritten_r10 = np.mean(rewritten_bge_recall_10)

print(
    "Recall@5 change:",
    round(rewritten_r5 - original_r5, 4)
)

print(
    "Recall@10 change:",
    round(rewritten_r10 - original_r10, 4)
)


# 13. Compare Multi-Query with Original BGE
print("\n" + "=" * 65)
print("MULTI-QUERY IMPROVEMENT")
print("=" * 65)

multi_r5 = np.mean(multi_query_recall_5)
multi_r10 = np.mean(multi_query_recall_10)

print(
    "Recall@5 change:",
    round(multi_r5 - original_r5, 4)
)

print(
    "Recall@10 change:",
    round(multi_r10 - original_r10, 4)
)


# 14. Multi-Query question-wise analysis
multi_improved = []
multi_worse = []
multi_unchanged = []

for result in query_comparison:

    original = result["original_r10"]
    multi = result["multi_query_r10"]

    if multi > original:
        multi_improved.append(result)

    elif multi < original:
        multi_worse.append(result)

    else:
        multi_unchanged.append(result)


print("\n" + "=" * 65)
print("MULTI-QUERY FAILURE ANALYSIS - RECALL@10")
print("=" * 65)

print("Improved questions:", len(multi_improved))
print("Worse questions:", len(multi_worse))
print("Unchanged questions:", len(multi_unchanged))


# 15. Save detailed comparison to JSON
output_path = "processed/multi_query_analysis.json"

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(
        query_comparison,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\n" + "=" * 65)
print("ANALYSIS SAVED")
print("=" * 65)

print("File:", output_path)
print("Total question comparisons:", len(query_comparison))
