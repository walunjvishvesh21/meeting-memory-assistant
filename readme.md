from pathlib import Path

readme = r'''# Meeting Memory Assistant

A Retrieval-Augmented Generation (RAG) system that lets users ask natural-language questions about meeting transcripts and receive answers grounded in retrieved transcript excerpts, with meeting and transcript-entry references.

This project was built as a one-week RAG assignment using the **Academic subset of the QMSum dataset**.

## Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [RAG Architecture](#rag-architecture)
- [Dataset](#dataset)
- [Technology Stack](#technology-stack)
- [Repository Files](#repository-files)
- [Setup](#setup)
- [Prepare the Data and Index](#prepare-the-data-and-index)
- [Run the Assistant](#run-the-assistant)
- [Evaluation](#evaluation)
- [Design Decisions](#design-decisions)
- [Limitations and Future Improvements](#limitations-and-future-improvements)
- [Troubleshooting](#troubleshooting)
- [Security](#security)

## Project Overview

Meeting transcripts can contain hundreds or thousands of speaker turns. Finding one specific fact by manually reading every transcript is time-consuming.

The Meeting Memory Assistant uses RAG to:

1. Convert meeting transcripts into searchable chunks.
2. Generate an embedding for each chunk.
3. store the embeddings in a FAISS vector index.
4. Retrieve relevant transcript excerpts for a user's question.
5. Pass the retrieved evidence to a language model.
6. Return a concise answer with the meeting ID and transcript-entry range used as evidence.

The assistant is designed to answer from the retrieved transcript context rather than from general model knowledge. When the retrieved excerpts do not provide enough evidence, it should say so instead of inventing an answer.

## Features

- Question answering over multiple meeting transcripts.
- Semantic retrieval using **BAAI/bge-small-en-v1.5**.
- Local vector search using **FAISS**.
- Original-query and rewritten-query retrieval.
- Reciprocal Rank Fusion (RRF) to combine the two result rankings.
- Answer generation using **Groq** with `openai/gpt-oss-20b`.
- Source references containing meeting IDs and transcript-entry ranges.
- Abstention instruction when retrieved evidence is insufficient.
- Separate retrieval and answer-evaluation scripts.

## RAG Architecture

```text
QMSum meeting transcripts
          |
          v
    Data exploration
          |
          v
   Transcript preparation
          |
          v
  Chunking (~300 words)
          |
          v
 BGE-small embeddings
          |
          v
       FAISS index
          |
          v
      User question
          |
          v
     Query rewriting
          |
          v
  BGE query embeddings
          |
          v
  FAISS similarity search
   (original + rewritten)
          |
          v
 Reciprocal Rank Fusion
          |
          v
    Top-k transcript chunks
          |
          v
  Groq language model
          |
          v
 Answer + meeting/entry references
```

### Retrieval details

- The same BGE model is used to embed transcript chunks and user queries.
- Embeddings are normalized before indexing/searching.
- FAISS uses `IndexFlatIP` (inner-product search). With normalized vectors, inner product is equivalent to cosine similarity.
- The current answer-generation flow retrieves up to 10 chunks for the original query and up to 10 for the rewritten query, then combines their rankings with RRF.
- The FAISS index and `chunks.json` must come from the same chunk ordering. Do not reorder or replace the chunks without rebuilding the index.

## Dataset

This project uses the **Academic** domain of QMSum.

- Dataset repository: https://github.com/Yale-LILY/QMSum
- Academic training file: `data/train.jsonl`
- Dataset used in exploration: 41 meetings.
- Total transcript entries observed: 33,605.
- Average transcript entries per meeting: approximately 819.63.
- Shortest meeting: 245 transcript entries.
- Longest meeting: 1,832 transcript entries.
- Average transcript-entry length: approximately 16.05 words.
- Empty transcript entries observed: 80 (approximately 0.24%).

A QMSum meeting record contains fields such as:

- `meeting_transcripts`: speaker-labelled transcript entries.
- `topic_list`: meeting topics and their relevant transcript spans.
- `general_query_list`: general questions and answers.
- `specific_query_list`: specific questions, answers, and relevant transcript spans.

The QMSum reference spans are zero-based. The project's chunk metadata uses one-based transcript-entry numbers; the evaluation code accounts for this difference.

**Dataset note:** Obtain QMSum from its official repository and follow its terms. Do not assume that the dataset is redistributed with this code.

## Technology Stack

| Component | Choice | Purpose |
|---|---|---|
| Language | Python 3.11 | Main implementation |
| Embedding model | `BAAI/bge-small-en-v1.5` | 384-dimensional text embeddings |
| Vector search | FAISS (`IndexFlatIP`) | Similarity search |
| Ranking combination | Reciprocal Rank Fusion | Combine original and rewritten query rankings |
| LLM provider | Groq API | Answer generation |
| LLM model | `openai/gpt-oss-20b` | Generate evidence-grounded answers |
| Environment variables | `python-dotenv` | Load the Groq API key |
| Numerical operations | NumPy | Load and handle embedding arrays |

## Repository Files

The main files used in the workflow are:

| File / directory | Purpose |
|---|---|
| `main.py` | Load and inspect the QMSum dataset / explore transcript structure |
| `data/` | Dataset files, including `train.jsonl` |
| `processed/chunks.json` | Prepared transcript chunks and their metadata |
| `test_embedding.py` | Generate and test BGE embeddings |
| `processed/embeddings.npy` | Saved chunk embeddings |
| `build_faiss_index.py` | Build and save the FAISS index from the embeddings |
| `processed/meeting_index.faiss` | Saved FAISS vector index |
| `semantic_search.py` | Semantic retrieval experiments |
| `evaluation.py` | Retrieval evaluation and comparison experiments |
| `answer_generation.py` | Retrieve chunks and generate an answer using Groq |
| `answer_evaluation.py` | Evaluate generated answers |
| `processed/answer_evaluation_results.json` | Saved answer-evaluation results |
| `.env` | Local API key configuration; do not commit this file |
| `.gitignore` | Excludes secrets and other local/generated files as configured |

Some generated files may not be committed to GitHub. The files listed above describe the workflow and expected artifacts; check the repository for the exact files present in your checkout.

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/walunjvishvesh21/meeting-memory-assistant.git
cd meeting-memory-assistant
```

### 2. Create and activate the Conda environment

Python 3.11 was used for this project.

```bash
conda create -n rag-env python=3.11 -y
conda activate rag-env
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install numpy sentence-transformers faiss-cpu groq python-dotenv
```

If the repository contains a maintained `requirements.txt`, you can instead install from it:

```bash
pip install -r requirements.txt
```

### 4. Configure the Groq API key

Create a file named `.env` in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Replace the placeholder with your own key. Never paste your real key into source code, commit it, or share it publicly.

The `.gitignore` file should contain:

```gitignore
.env
__pycache__/
*.py[cod]
```

## Prepare the Data and Index

The assistant expects these generated artifacts:

```text
processed/
    chunks.json
    embeddings.npy
    meeting_index.faiss
```

Use the project's data-preparation/chunking workflow to create `processed/chunks.json` from the QMSum transcripts. The chunking strategy groups nearby speaker turns into chunks targeting approximately 300 words and splits unusually long transcript entries into smaller parts. Speaker labels and transcript-entry ranges are retained as metadata.

### Generate embeddings

After `processed/chunks.json` exists, run:

```bash
python test_embedding.py
```

The embedding file is expected at:

```text
processed/embeddings.npy
```

For the explored dataset, the embedding matrix had shape `(2256, 384)`.

### Build the FAISS index

Run:

```bash
python build_faiss_index.py
```

Expected output for the current dataset:

```text
FAISS index created successfully!
Total vectors: 2256
Dimensions: 384
```

If the chunk file or embeddings change, regenerate the FAISS index so that vector positions still match the corresponding chunk positions.

## Run the Assistant

Make sure the Conda environment is active and the `.env` file is configured.

```bash
conda activate rag-env
python answer_generation.py
```

Enter a question when prompted, for example:

```text
What is an ear-plug microphone?
```

The program prints the retrieved transcript excerpts, then the generated answer and its source references.

A successful run should report that the BGE model and FAISS index loaded. For the current processed dataset, the index contains 2,256 vectors with 384 dimensions.

## Evaluation

The project evaluates retrieval separately from answer generation.

### Retrieval evaluation

The retrieval evaluation used 218 QMSum questions from 41 meetings. QMSum's annotated relevant transcript spans were used to determine whether a retrieved chunk overlaps the reference evidence. The evaluation searches within the corresponding meeting for each reference question; this is a meeting-specific evaluation and is not identical to the assistant's normal global search across all meetings.

Observed dataset-level results:

| Retrieval method | Recall@5 | Recall@10 |
|---|---:|---:|
| BGE semantic search | 0.7668 | 0.8631 |
| BM25 | 0.5711 | 0.7691 |
| Hybrid BGE + BM25 (RRF) | 0.7125 | 0.8333 |

Additional query-rewriting experiments produced mixed results. Rule-based rewriting reached Recall@10 of 0.8792, while multi-query BGE with RRF reached 0.8723. These results are specific to this dataset and evaluation setup; they do not establish that query rewriting is always better.

### Answer evaluation

A 10-question answer-evaluation sample produced these average scores:

| Metric | Average |
|---|---:|
| Faithfulness | 4.6 / 5 |
| Answer relevance | 4.6 / 5 |
| Citation accuracy | 2.3 / 5 |
| Abstention quality | True for 9 / 10 cases |

The answer-evaluation results exposed areas that need improvement:

- Some answers included details not explicitly supported by the retrieved transcript.
- Citation formatting was inconsistent, and the citation checker did not always recognize the entry-range references.
- A broad question such as “Summarize the main discussion in the meeting” is ambiguous when the system searches across all meetings without a meeting ID.
- A retrieval miss can cause an answer to abstain even when the answer exists elsewhere in the full dataset.
- One evaluated response was empty.

### Run the evaluation scripts

```bash
python evaluation.py
python answer_evaluation.py
```

The exact prompts and output depend on the evaluation scripts and their configured test questions.

## Design Decisions

### Chunking

Transcript turns were grouped into chunks targeting approximately 300 words. This keeps nearby discussion together while preserving speaker labels and transcript-entry ranges for source references. Very long individual entries are split into parts so they can be embedded and retrieved.

### Embedding model

`BAAI/bge-small-en-v1.5` was selected because it is a compact, retrieval-oriented sentence embedding model. It produces 384-dimensional vectors and supports local inference.

### Vector index

FAISS `IndexFlatIP` was selected for exact inner-product search over the normalized embeddings. This keeps the retrieval implementation local and straightforward.

### Answer generation

Groq-hosted `openai/gpt-oss-20b` generates the answer from retrieved excerpts. The prompt instructs the model not to invent facts, to cite the meeting and transcript-entry range, and to abstain when the retrieved evidence is insufficient.

## Limitations and Future Improvements

1. **Retrieval coverage:** Relevant evidence can be missed, especially when a question uses wording different from the transcript.
2. **Global versus meeting-specific search:** The current question-answering flow searches across the whole collection. An optional meeting filter would reduce ambiguity for questions about a particular meeting.
3. **Citation reliability:** Enforce a consistent citation format and validate every cited meeting and transcript-entry range programmatically.
4. **Grounded answers:** Keep answers limited to facts explicitly present in retrieved excerpts; avoid adding plausible but unsupported descriptions.
5. **Abstention:** Distinguish “not found in the retrieved excerpts” from “not present anywhere in the complete dataset.”
6. **Evaluation:** Increase the answer-evaluation sample and include questions with known answers, unanswerable questions, and meeting-specific questions.

## Troubleshooting

### `GROQ_API_KEY not found in .env file`

- Confirm that `.env` is in the project root.
- Confirm the variable is named `GROQ_API_KEY`.
- Make sure the key is not surrounded by extra quotes or spaces.

### `processed/meeting_index.faiss` not found

Run the embedding and FAISS-index creation steps. Confirm that the `processed/` directory contains the index file.

### FAISS vector count does not match chunk count

Rebuild the index from the current `processed/embeddings.npy`. Ensure that the embeddings and `chunks.json` were generated from the same ordered chunk list.

### NumPy / scikit-learn binary compatibility error

Activate the intended Conda environment before running the scripts:

```bash
conda activate rag-env
```

Avoid mixing packages from the `base` environment with `rag-env`.

### Hugging Face connection or authentication warnings

The BGE model may still load if it is already cached locally. If the model is not cached, ensure that the machine can access Hugging Face and allow the model download to finish. An optional Hugging Face token can help with rate limits.

## Security

- Keep `.env` out of Git.
- Never commit API keys or credentials.
- Do not publish private meeting transcripts.
- Check dataset terms before redistributing QMSum data or generated derivatives.

## Author

**Vishvesh Walunj**

GitHub: https://github.com/walunjvishvesh21

Repository: https://github.com/walunjvishvesh21/meeting-memory-assistant

