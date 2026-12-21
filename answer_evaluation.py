
import os
import json
import re
import time
import numpy as np

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer


# ============================================================
# 1. LOAD GROQ API
# ============================================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env")

client = Groq(api_key=api_key)

GROQ_MODEL = "openai/gpt-oss-20b"


# ============================================================
# 2. LOAD EMBEDDING MODEL
# ============================================================

print("Loading BGE model...")

model = SentenceTransformer("BAAI/bge-small-en-v1.5")


# ============================================================
# 3. LOAD CHUNKS AND EMBEDDINGS
# ============================================================

with open("processed/chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

embeddings = np.load("processed/embeddings.npy")

if len(chunks) != len(embeddings):
    raise ValueError(
        f"Chunks ({len(chunks)}) and embeddings "
        f"({len(embeddings)}) do not match."
    )


# ============================================================
# 4. QUERY REWRITING
# ============================================================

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

    # Do not use an empty rewritten query
    return rewritten if rewritten.strip() else query


# ============================================================
# 5. RECIPROCAL RANK FUSION
# ============================================================

def reciprocal_rank_fusion(rankings, k=60):

    scores = {}

    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            scores[index] = (
                scores.get(index, 0) + 1 / (k + rank)
            )

    return sorted(
        scores,
        key=scores.get,
        reverse=True
    )


# ============================================================
# 6. RETRIEVE RELEVANT CHUNKS
# ============================================================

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

    original_scores = np.dot(
        embeddings,
        original_embedding
    )

    rewritten_scores = np.dot(
        embeddings,
        rewritten_embedding
    )

    original_ranking = np.argsort(
        original_scores
    )[::-1][:top_k]

    rewritten_ranking = np.argsort(
        rewritten_scores
    )[::-1][:top_k]

    combined_ranking = reciprocal_rank_fusion([
        original_ranking,
        rewritten_ranking
    ])

    return [
        chunks[index]
        for index in combined_ranking[:top_k]
    ]


# ============================================================
# 7. GROQ RESPONSE HELPER WITH RETRIES
# ============================================================

def call_groq(messages, temperature=0.2, max_attempts=3):

    for attempt in range(1, max_attempts + 1):

        try:

            response = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=messages,
                temperature=temperature,
                max_completion_tokens=2048
            )

            if not response.choices:
                raise RuntimeError(
                    "Groq returned no response choices."
                )

            choice = response.choices[0]
            message = choice.message

            answer = message.content

            if isinstance(answer, str):
                answer = answer.strip()

            if answer:
                return answer

            finish_reason = choice.finish_reason

            print(
                f"Attempt {attempt}: Groq returned "
                f"empty content. Finish reason: {finish_reason}"
            )

            if attempt < max_attempts:
                time.sleep(attempt * 2)

        except Exception as error:

            print(
                f"Groq API error on attempt "
                f"{attempt}: {error}"
            )

            if attempt == max_attempts:
                raise RuntimeError(
                    "Groq API failed after multiple attempts."
                ) from error

            time.sleep(attempt * 2)

    raise RuntimeError(
        "Answer generation failed: Groq returned "
        "empty content after 3 attempts."
    )


# ============================================================
# 8. GENERATE ANSWER
# ============================================================

def generate_answer(question, retrieved_chunks):

    if not retrieved_chunks:
        raise ValueError("No retrieved chunks available.")

    context = ""

    for i, chunk in enumerate(retrieved_chunks, start=1):

        context += (
            f"\nSource {i}\n"
            f"Meeting ID: {chunk['meeting_id']}\n"
            f"Transcript entries: "
            f"{chunk['start_entry']}-{chunk['end_entry']}\n"
            f"Transcript: {chunk['text']}\n"
        )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a meeting transcript question-answering assistant. "
                "Answer using ONLY the provided retrieved transcript excerpts. "
                "Do not invent facts or technical details. "
                "Cite the exact meeting_id and transcript entry range "
                "from the source metadata. Use IDs exactly as provided, "
                "such as meeting_1. Do not create alternative meeting labels. "
                "If the retrieved excerpts do not contain enough evidence, "
                "clearly say that the retrieved excerpts do not provide "
                "enough information. Do not claim that the entire dataset "
                "lacks information because only retrieved excerpts are given. "
                "Keep the answer clear and concise."
            )
        },
        {
            "role": "user",
            "content": (
                f"Question: {question}\n\n"
                f"Retrieved transcript context:\n{context}"
            )
        }
    ]

    print("Calling Groq API...")

    answer = call_groq(
        messages,
        temperature=0.2
    )

    return answer


# ============================================================
# 9. PROGRAMMATIC CITATION VALIDATION
# ============================================================

def validate_citations(answer, retrieved_chunks):

    valid_sources = {
        (
            chunk["meeting_id"],
            chunk["start_entry"],
            chunk["end_entry"]
        )
        for chunk in retrieved_chunks
    }

    cited_meetings = set(
        re.findall(
            r"\bmeeting_\d+\b",
            answer,
            re.IGNORECASE
        )
    )

    entry_ranges = re.findall(
    r"\b(?:transcript\s+)?entries?\s*(\d+)\s*[-–]\s*(\d+)",
    answer,
    re.IGNORECASE
)

    issues = []

    if not cited_meetings:
        issues.append("No meeting ID citation found.")

    if not entry_ranges:
        issues.append("No transcript entry range citation found.")

    valid_meeting_ids = {
        source[0].lower()
        for source in valid_sources
    }

    for meeting_id in cited_meetings:

        if meeting_id.lower() not in valid_meeting_ids:
            issues.append(
                f"Meeting ID {meeting_id} was not retrieved."
            )

    for start, end in entry_ranges:

        start = int(start)
        end = int(end)

        matching_range = any(
            source_start <= start
            and end <= source_end
            for _, source_start, source_end in valid_sources
        )

        if not matching_range:
            issues.append(
                f"Entry range {start}-{end} "
                "does not match a retrieved source range."
            )

    return {
        "valid": len(issues) == 0,
        "issues": issues
    }


# ============================================================
# 10. EVALUATE ANSWER USING LLM JUDGE
# ============================================================

def evaluate_answer(question, answer, retrieved_chunks):

    if not answer or not answer.strip():
        raise ValueError(
            "Cannot evaluate an empty generated answer."
        )

    evidence = ""

    for i, chunk in enumerate(retrieved_chunks, start=1):

        evidence += (
            f"\nSource {i}\n"
            f"Meeting ID: {chunk['meeting_id']}\n"
            f"Entries: {chunk['start_entry']}-"
            f"{chunk['end_entry']}\n"
            f"Text: {chunk['text']}\n"
        )

    judge_prompt = f"""
You are an independent evaluator of a meeting RAG system.

Evaluate the generated answer using ONLY the retrieved evidence.
Do not assume that the entire dataset was searched.

QUESTION:
{question}

GENERATED ANSWER:
{answer}

RETRIEVED EVIDENCE:
{evidence}

Evaluate these criteria:

1. faithfulness:
Score from 1 to 5.
Are all factual claims supported by the retrieved evidence?

2. citation_accuracy:
Score from 1 to 5.
Do cited meeting IDs and transcript entry ranges exist in
the retrieved evidence and support their associated claims?
If the answer has no citations, give score 1.
If a citation refers to a source not retrieved, penalize it.

3. answer_relevance:
Score from 1 to 5.
Does the answer address the user's question?

4. abstention_quality:
Return true if the answer correctly refuses when evidence
is insufficient, or answers when sufficient evidence exists.
Return false otherwise.

Also provide:
- unsupported_claims: list of unsupported factual claims.
- citation_issues: list of citation problems.
- explanation: short explanation.

IMPORTANT:
A reasonable-sounding claim is not automatically supported.
Do not reward an empty answer.
Do not treat lack of evidence in retrieved excerpts as proof
that the entire dataset contains no such information.

Return ONLY valid JSON in this exact structure:

{{
  "faithfulness": 1,
  "citation_accuracy": 1,
  "answer_relevance": 1,
  "abstention_quality": false,
  "unsupported_claims": [],
  "citation_issues": [],
  "explanation": "Your explanation"
}}
"""

    response_text = call_groq(
        [{"role": "user", "content": judge_prompt}],
        temperature=0
    )

    # Extract JSON from judge response
    match = re.search(
        r"\{.*\}",
        response_text,
        re.DOTALL
    )

    if not match:
        raise ValueError(
            "Could not find valid JSON in judge response:\n"
            + response_text
        )

    evaluation = json.loads(match.group())

    required_keys = {
        "faithfulness",
        "citation_accuracy",
        "answer_relevance",
        "abstention_quality",
        "unsupported_claims",
        "citation_issues",
        "explanation"
    }

    if not required_keys.issubset(evaluation):
        raise ValueError(
            "Judge response is missing required evaluation fields."
        )

    # Additional deterministic citation check
    citation_check = validate_citations(
        answer,
        retrieved_chunks
    )

    evaluation["programmatic_citation_check"] = citation_check

    # If citations are invalid, cap the citation score
    if not citation_check["valid"]:
        evaluation["citation_accuracy"] = min(
            int(evaluation["citation_accuracy"]),
            2
        )

        evaluation["citation_issues"].extend(
            citation_check["issues"]
        )

    return evaluation


# ============================================================
# 11. RUN EVALUATION
# ============================================================

if __name__ == "__main__":

    question = input(
        "\nEnter your evaluation question: "
    ).strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    print("\nRetrieving evidence...")

    retrieved_chunks = retrieve_chunks(question)

    if not retrieved_chunks:
        raise RuntimeError(
            "Retrieval returned no relevant chunks."
        )

    print("\nRetrieved sources:")

    for chunk in retrieved_chunks:
        print(
            chunk["meeting_id"],
            "| Entries:",
            chunk["start_entry"],
            "-",
            chunk["end_entry"]
        )

    print("\nGenerating answer...")

    answer = generate_answer(
        question,
        retrieved_chunks
    )

    print("\n" + "=" * 60)
    print("GENERATED ANSWER")
    print("=" * 60)

    print(answer)

    print("\nEvaluating answer with Groq LLM judge...")

    evaluation = evaluate_answer(
        question,
        answer,
        retrieved_chunks
    )

    print("\n" + "=" * 60)
    print("ANSWER QUALITY EVALUATION")
    print("=" * 60)

    print(
        "Faithfulness:",
        evaluation["faithfulness"],
        "/ 5"
    )

    print(
        "Citation Accuracy:",
        evaluation["citation_accuracy"],
        "/ 5"
    )

    print(
        "Answer Relevance:",
        evaluation["answer_relevance"],
        "/ 5"
    )

    print(
        "Abstention Quality:",
        evaluation["abstention_quality"]
    )

    print("\nUnsupported Claims:")

    print(
        json.dumps(
            evaluation["unsupported_claims"],
            indent=4
        )
    )

    print("\nCitation Issues:")

    print(
        json.dumps(
            evaluation["citation_issues"],
            indent=4
        )
    )

    print("\nProgrammatic Citation Check:")

    print(
        json.dumps(
            evaluation["programmatic_citation_check"],
            indent=4
        )
    )

    print("\nExplanation:")
    print(evaluation["explanation"])

    # Save result
    result = {
        "question": question,
        "generated_answer": answer,
        "retrieved_sources": [
            {
                "meeting_id": chunk["meeting_id"],
                "start_entry": chunk["start_entry"],
                "end_entry": chunk["end_entry"]
            }
            for chunk in retrieved_chunks
        ],
        "evaluation": evaluation
    }

    os.makedirs("processed", exist_ok=True)

    output_path = (
        "processed/answer_evaluation_results.json"
    )

    if os.path.exists(output_path):

        with open(
            output_path,
            "r",
            encoding="utf-8"
        ) as file:

            all_results = json.load(file)

    else:
        all_results = []

    all_results.append(result)

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nEvaluation saved to:", output_path)
