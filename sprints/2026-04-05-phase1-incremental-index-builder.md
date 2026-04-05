# Phase 1 Incremental Index Builder Sprint

## Scope

- Build `ingest.py` for bootstrap and upsert indexing of `.pdf`, `.md`, and `.txt` documents.
- Persist versioned local snapshots containing JSONL metadata and an HNSW ANN index.
- Build an always-on FastAPI retrieval service exposing `POST /retrieve`.
- Keep the system single-machine and read-only from the retrieval path.

## Assumptions

- `OPENAI_API_KEY` is available in the environment.
- Default embedding model is `text-embedding-3-small`.
- PDF support is limited to text-extractable PDFs; OCR is out of scope.
- Snapshot reload for the retrieval service is manual in v1.

## Architectural Decisions

- Use Python with FastAPI for the retrieval service.
- Use JSONL files as the source of truth for document and chunk metadata.
- Use `hnswlib` for ANN indexing.
- Use semantic contiguous chunking so full-document reconstruction remains exact.
- Handle updates incrementally with upserts and tombstones; reserve full rebuilds for maintenance.

## Tasks

1. Scaffold the Python project, configuration, and data models.
2. Implement document loading for `.md`, `.txt`, and text-based `.pdf`.
3. Implement semantic contiguous chunking and OpenAI embedding integration.
4. Implement snapshot persistence for documents, chunks, manifests, and ANN artifacts.
5. Implement bootstrap and upsert ingest flows in `ingest.py`.
6. Implement retrieval service startup loading and `POST /retrieve`.
7. Add tests for chunk reconstruction, snapshot persistence, upsert behavior, and retrieval.
8. Run verification and review diffs for correctness and side effects.

## Risks

- `hnswlib` delete behavior may require tombstone filtering in metadata.
- PDF text extraction quality may vary across files.
- Embedding API failures or rate limits can interrupt ingest runs.

## Verification Strategy

- Unit test chunk reconstruction and metadata persistence.
- Integration test ingest bootstrap and upsert on fixture corpora.
- Integration test retrieval against a committed snapshot.
- Review diffs to ensure the implementation remains within the approved Phase 1 scope.
