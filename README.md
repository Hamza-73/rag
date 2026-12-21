# RAG

A minimal, readable Retrieval-Augmented Generation (RAG) assistant in a single Python file. It indexes plain-text documents into a local vector database, retrieves the most relevant passages for a question, and asks a local LLM (via Ollama) to answer using only that context.

The goal is to show the full RAG loop — load → chunk → embed → store → retrieve → prompt → answer — without any framework or hidden magic.

## How it works

```
documents/*.txt
      │
      ▼
  load_documents()        read every .txt file
      │
      ▼
  split_into_chunks()     fixed-size character chunks with overlap
      │
      ▼
  SentenceTransformer     all-MiniLM-L6-v2 embeddings (normalized)
      │
      ▼
  Chroma (persistent)     cosine similarity index in ./chroma_db
      │
      ▼
  retrieve_context()      top-k nearest chunks for the question
      │
      ▼
  generate_answer()       llama3.2 answers from context only
```

Key details:

- **Chunking** — 800 characters per chunk with 120 characters of overlap, so sentences that straddle a boundary are not lost.
- **Embeddings** — `sentence-transformers/all-MiniLM-L6-v2`, a small CPU-friendly model. Vectors are normalized, and the collection uses cosine distance.
- **Storage** — Chroma's `PersistentClient`, so the index survives restarts. Repeated runs use `upsert` with stable IDs (`<filename>-<chunk index>`), so re-ingesting updates records instead of duplicating them.
- **Grounding** — the prompt tells the model to answer only from the retrieved context, to say "I don't have enough information in the provided documents." otherwise, and to treat the context as data rather than instructions.
- **Transparency** — after each answer, the app prints the source files that were retrieved.

## Prerequisites

- Python 3.9+
- [Ollama](https://ollama.com) running locally

Pull the model used by the script:

```bash
ollama pull llama3.2
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

1. Put `.txt` files in the `documents/` folder (three sample policy files are included).
2. Run the app:

```bash
python rag.py
```

3. Ask questions at the prompt. Type `exit` or `quit` to stop.

```
Welcome to the Beginner RAG Assistant
Indexed 3 chunks from 3 files.

Ask questions about your documents.
Type 'exit' to close the application.

You: How long does shipping take?

Assistant:
Standard shipping takes 5-7 business days...

Retrieved sources:
- shipping-policy.txt
```

Documents are re-indexed on every start, so edits to existing files are picked up automatically. To rebuild from scratch, delete the `chroma_db/` directory.

## Project structure

```
.
├── rag.py                     # the entire application
├── requirements.txt
├── documents/                 # your knowledge base (.txt)
│   ├── company-faq.txt
│   ├── refund-policy.txt
│   └── shipping-policy.txt
└── chroma_db/                 # generated vector store (git-ignored)
```