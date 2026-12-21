
import os
import json
import re
import numpy as np
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

# 1. Load API key
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

client = Groq(api_key=api_key)

# 2. Load BGE embedding model
print("Loading BGE model...")
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

# 3. Load chunks and embeddings
with open("processed/chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

embeddings = np.load("processed/embeddings.npy")

# 4. Rules-based query rewriting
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

    return " ".join(
        word for word in query.split()
        if word not in stopwords
    )


# 5. Reciprocal Rank Fusion
def reciprocal_rank_fusion(rankings, k=60):
    scores = {}

    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            scores[index] = scores.get(index, 0) + 1 / (k + rank)

    return sorted(scores, key=scores.get, reverse=True)


# 6. Retrieve relevant chunks
def retrieve_chunks(query, top_k=10):
    rewritten_query = rewrite_query(query)

    original_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    rewritten_embedding = model.encode(
        rewritten_query,
        normalize_embeddings=True
    )

    original_scores = np.dot(embeddings, original_embedding)
    rewritten_scores = np.dot(embeddings, rewritten_embedding)

    original_ranking = np.argsort(original_scores)[::-1][:top_k]
    rewritten_ranking = np.argsort(rewritten_scores)[::-1][:top_k]

    combined_ranking = reciprocal_rank_fusion([
        original_ranking,
        rewritten_ranking
    ])

    return [chunks[index] for index in combined_ranking[:top_k]]


# 7. Generate answer using Groq
def generate_answer(question, retrieved_chunks):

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
                    "provided transcript context. Do not invent facts. "
                    "If the context does not contain enough evidence, "
                    "clearly say that the provided transcripts do not "
                    "contain enough information to answer. "
                    "Keep the answer concise. "
                    "Mention the meeting ID and transcript entry numbers "
                    "that support your answer."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Question: {question}\n\n"
                    f"Transcript context:\n{context}"
                )
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content


# 8. Ask a question
question = input("\nAsk a question about the meetings: ")

# 9. Retrieve evidence
print("\nSearching meeting transcripts...")
retrieved_chunks = retrieve_chunks(question)

print("\nRetrieved sources:")
for rank, chunk in enumerate(retrieved_chunks, start=1):
    print(
        f"{rank}. {chunk['meeting_id']} | "
        f"Entries {chunk['start_entry']}-{chunk['end_entry']}"
    )

# 10. Generate final answer
print("\nGenerating answer using Groq...")
answer = generate_answer(question, retrieved_chunks)

print("\n" + "=" * 60)
print("FINAL ANSWER")
print("=" * 60)
print(answer)
print("=" * 60)
