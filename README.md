# Hybrid Knowledge Assistant

Hybrid Knowledge Assistant is a local terminal-based RAG agent for PDFs, Markdown, and text files. It builds a local vector index with OpenAI embeddings, serves a lightweight retrieval API, and runs a terminal agent that can answer from a single chunk or reconstruct full documents when deeper context is required.

## Features

- Incremental local ingestion for `.pdf`, `.md`, and `.txt`
- Local ANN retrieval over embedded chunks
- Read-only document tools: `search_chunks`, `read`, `grep`, and `ls`
- Terminal agent with live tool traces and streamed answers
- Full-document reconstruction when the answer needs multiple chunks from the same document

## Project Layout

- [ingest.py](ingest.py): bootstrap or upsert documents into the local index
- [app/main.py](app/main.py): FastAPI app exposing `POST /retrieve`
- [chat.py](chat.py): terminal chat entrypoint
- [app/agent](app/agent): agent runtime, tools, policy, and snapshot access
- [tests](tests): unit and integration tests

## Requirements

- Python 3.11+
- OpenAI API key

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`.

## Ingest Documents

```bash
python ingest.py --mode bootstrap --source-dir /path/to/docs --artifact-root artifacts
```

Supported inputs:
- `.pdf`
- `.md`
- `.txt`

PDF support is limited to text-extractable PDFs in the current version.

## Run Retrieval API

```bash
uvicorn app.main:app --reload
```

The retrieval endpoint is:

```text
POST http://127.0.0.1:8000/retrieve
```

## Run Terminal Agent

```bash
python chat.py
```

The terminal agent:
- grounds each turn with retrieval
- decides whether a single chunk is enough or full reconstruction is needed
- shows tool activity live in the terminal

Commands:
- `/help`
- `/reset`
- `/quit`

## Verification

```bash
OPENAI_API_KEY=test-key .venv/bin/pytest -q
.venv/bin/python -m compileall app ingest.py chat.py
```

## Notes

- Local artifacts, session databases, and input PDFs are ignored from version control.
- This folder currently lives inside a larger parent git repository. If you want to push only this project to GitHub, create or initialize a separate git repo for this directory before pushing.
