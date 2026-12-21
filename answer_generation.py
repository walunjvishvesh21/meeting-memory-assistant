
import os
import json
import re
import numpy as np
import faiss

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. LOAD GROQ API KEY
# ==========================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

client = Groq(api_key=api_key)


# ==========================================
# 2. LOAD BGE EMBEDDING MODEL
# ==========================================

print("Loading BGE embedding model...")

model = SentenceTransformer("BAAI/bge-small-en-v1.5")

print("BGE model loaded successfully!")


# ==========================================
# 3. LOAD CHUNKS AND FAISS INDEX
# ==========================================

with open("processed/chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

index = faiss.read_index("processed/meeting_index.faiss")

print("FAISS index loaded successfully!")
print("Total vectors:", index.ntotal)
print("Embedding dimensions:", index.d)

if index.ntotal != len(chunks):
    raise ValueError(
        "Mismatch between FAISS index vectors and transcript chunks!"
    )


# ==========================================
# 4. QUERY REWRITING
# ==========================================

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

    rewritten_query = " ".join(
        word for word in query.split()
        if word not in stopwords
    )

    return rewritten_query if rewritten_query else query


# ==========================================
# 5. RECIPROCAL RANK FUSION
# ==========================================

def reciprocal_rank_fusion(rankings, k=60):

    scores = {}

    for ranking in rankings:

        for rank, index_id in enumerate(ranking, start=1):

            if index_id == -1:
                continue

            scores[index_id] = (
                scores.get(index_id, 0) + 1 / (k + rank)
            )

    return sorted(
        scores,
        key=scores.get,
        reverse=True
    )


# ==========================================
# 6. RETRIEVE RELEVANT CHUNKS USING FAISS
# ==========================================

def retrieve_chunks(query, top_k=10):

    rewritten_query = rewrite_query(query)

    # Convert original query into embedding
    original_embedding = model.encode(
        query,
        normalize_embeddings=True
    ).astype("float32")

    # Convert rewritten query into embedding
    rewritten_embedding = model.encode(
        rewritten_query,
        normalize_embeddings=True
    ).astype("float32")

    # Search original query in FAISS
    original_scores, original_indices = index.search(
        original_embedding.reshape(1, -1),
        top_k
    )

    # Search rewritten query in FAISS
    rewritten_scores, rewritten_indices = index.search(
        rewritten_embedding.reshape(1, -1),
        top_k
    )

    # Combine both rankings using RRF
    combined_ranking = reciprocal_rank_fusion([
        original_indices[0].tolist(),
        rewritten_indices[0].tolist()
    ])

    # Return corresponding transcript chunks
    retrieved_chunks = [
        chunks[index_id]
        for index_id in combined_ranking[:top_k]
        if 0 <= index_id < len(chunks)
    ]

    return retrieved_chunks


# ==========================================
# 7. GENERATE ANSWER USING GROQ
# ==========================================

def generate_answer(question, retrieved_chunks):

    if not retrieved_chunks:
        return "The retrieved transcript excerpts do not contain enough information to answer this question."

    context = ""

    for i, chunk in enumerate(retrieved_chunks, start=1):

        context += (
            f"\nSource {i}\n"
            f"Meeting ID: {chunk['meeting_id']}\n"
            f"Transcript entries: {chunk['start_entry']} - "
            f"{chunk['end_entry']}\n"
            f"Transcript: {chunk['text']}\n"
        )

    response = client.chat.completions.create(

        model="openai/gpt-oss-20b",

        messages=[

            {
                "role": "system",
                "content": (
                    "You are a meeting transcript assistant. "
                    "Answer the user's question using only the "
                    "provided retrieved transcript excerpts. "
                    "Do not invent or assume facts. "
                    "If the excerpts do not contain enough evidence, "
                    "clearly say that the retrieved excerpts do not "
                    "contain enough information to answer. "
                    "Do not claim that information is absent from all "
                    "meetings when only retrieved excerpts were checked. "
                    "Keep the answer concise. "
                    "Mention the meeting ID and transcript entry numbers "
                    "that support your answer. "
                    "Do not add descriptive details that are not "
                    "supported by the transcript."
                )
            },

            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\n"
                    f"Retrieved transcript context:\n{context}"
                )
            }

        ],

        temperature=0.2
    )

    return response.choices[0].message.content


# ==========================================
# 8. ASK USER A QUESTION
# ==========================================

question = input("\nAsk a question about the meetings: ")


# ==========================================
# 9. RETRIEVE EVIDENCE
# ==========================================

print("\nSearching meeting transcripts using FAISS...")

retrieved_chunks = retrieve_chunks(question)

print("\nRetrieved sources:")

for rank, chunk in enumerate(retrieved_chunks, start=1):

    print(f"\nSource {rank}")

    print(f"Meeting: {chunk['meeting_id']}")

    print(
        f"Transcript entries: "
        f"{chunk['start_entry']}-{chunk['end_entry']}"
    )

    print("Transcript text:")
    print(chunk["text"])

    print("-" * 80)


# ==========================================
# 10. GENERATE FINAL ANSWER
# ==========================================

print("\nGenerating answer using Groq...")

answer = generate_answer(question, retrieved_chunks)

print("\n" + "=" * 60)
print("FINAL ANSWER")
print("=" * 60)

print(answer)

print("=" * 60)
