# Product Requirements Document (PRD)

## Project: Local Virtual Filesystem RAG Agent

---

# 1. Overview

Build a local AI assistant that combines:

- Vector search (ANN / HNSW)
- Chunk-based document storage
- Virtual filesystem abstraction
- Tool-using agent (OpenAI Agent SDK)

The system enables an AI agent to:

- Search across large document sets efficiently
- Expand relevant documents fully when needed
- Explore documents using filesystem-like tools (cat, grep, ls)
- Provide high-quality, context-rich answers

---

# 2. Problem Statement

Traditional RAG systems:

- Retrieve isolated chunks
- Lose cross-section context
- Fail on multi-page reasoning

Full-document approaches:

- Too slow
- Too expensive
- Not scalable

We need a hybrid system that:

- Scales like RAG
- Reasons like full-document reading

---

# 3. Goals

### Primary Goals

- Efficient semantic retrieval using ANN
- Accurate document reconstruction from chunks
- Agent-driven exploration of documents
- Low-latency local execution

### Secondary Goals

- Extensible architecture
- Simple local deployment
- Clear separation of retrieval vs reasoning

---

# 4. Non-Goals

- No write/mutation support (read-only system)
- No distributed scaling (single-machine only)
- No real OS-level filesystem integration

---

# 5. System Architecture

## 5.1 High-Level Flow

User Query → Vector Search (ANN) → Top-K Chunks → Group by Document → Select Candidate Docs → Reconstruct Full Docs → Agent Exploration (tools) → Final Answer

---

## 5.2 Core Components

### 1. Document Ingestion

- Input: markdown/text files
- Output: chunked documents with metadata

Metadata Schema:

```
{
  "doc_id": string,
  "path": string,
  "chunk_index": number,
  "text": string
}
```

---

### 2. Embedding & Vector Index

- Model: OpenAI embeddings or local embedding model
- Index: HNSW (via hnswlib / FAISS / Chroma)

Responsibilities:

- Store embeddings
- Perform ANN search

API:

```
search(query_embedding, k) -> [chunk_ids]
```

---

### 3. Chunk Store

Storage options:

- JSON
- SQLite

Responsibilities:

- Store chunk text + metadata
- Enable lookup by doc\_id

---

### 4. Reconstruction Engine

Function:

```
reconstruct(doc_id) -> full_document
```

Steps:

1. Fetch all chunks where doc\_id matches
2. Sort by chunk\_index
3. Join text

---

### 5. Virtual Filesystem Layer

Expose logical tools:

#### ls(path)

- Lists available documents or directories

#### cat(path)

- Reconstructs and returns full document

#### grep(pattern, path)

- Searches inside reconstructed document

#### find(keyword)

- Searches documents by name or metadata

---

### 6. Agent Layer (OpenAI Agent SDK)

Responsibilities:

- Decide which tool to use
- Control exploration flow
- Combine retrieved information

Tools exposed to agent:

- search\_chunks(query)
- cat(path)
- grep(pattern, path)
- ls(path)

---

# 6. Retrieval Strategy

## Step 1: ANN Search

- Convert query → embedding
- Retrieve top-K chunks

## Step 2: File Aggregation

Group chunks by doc\_id

Score per document:

- Count of chunks
- Average similarity

## Step 3: Candidate Selection

- Select top N documents

---

# 7. Exploration Strategy

Agent may:

- Directly answer from chunks OR
- Expand documents using cat OR
- Refine using grep

---

# 8. APIs

## search\_chunks

Input:

```
{ query: string, k: number }
```

Output:

```
[ { doc_id, chunk_index, text, score } ]
```

---

## cat

Input:

```
{ path: string }
```

Output:

```
full document string
```

---

## grep

Input:

```
{ pattern: string, path: string }
```

Output:

```
matching lines
```

---

# 9. Data Flow Example

Query: "OAuth redirect mismatch"

1. ANN search returns chunks:

   - auth/oauth (2 chunks)
   - auth/troubleshooting (1 chunk)

2. Group by doc:

   - auth/oauth → high relevance

3. Agent calls:

   - cat(/auth/oauth.md)

4. System reconstructs full doc

5. Agent calls:

   - grep("redirect", /auth/oauth.md)

6. Agent answers

---

# 10. Performance Considerations

- Limit top-K chunks (e.g., 5–10)
- Limit reconstructed docs (e.g., 2–3)
- Cache reconstructed documents
- Avoid repeated DB calls

---

# 11. Risks & Mitigations

## Risk: Poor retrieval quality

Mitigation:

- Hybrid search (keyword + semantic)

## Risk: Large documents

Mitigation:

- Partial reconstruction
- Section-level chunking

## Risk: Token overload

Mitigation:

- Selective context extraction

---

# 12. Future Enhancements

- Multi-hop retrieval
- Learning-based document ranking
- Cross-document reasoning
- Codebase support

---

# 13. Tech Stack (Suggested)

- Python
- hnswlib / FAISS
- OpenAI embeddings
- OpenAI Agent SDK
- SQLite / JSON storage

---

# 14. Success Criteria

- Query latency < 1–2 seconds
- Accurate answers on multi-section queries
- Reduced hallucination vs naive RAG

---

# End of PRD

