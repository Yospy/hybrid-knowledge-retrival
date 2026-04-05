from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ChunkingConfig(BaseModel):
    target_chars: int = 1200
    max_chars: int = 1800
    min_chars: int = 400


class IndexConfig(BaseModel):
    space: str = "cosine"
    m: int = 16
    ef_construction: int = 200
    ef_search: int = 50


class IngestConfig(BaseModel):
    source_dir: Path
    artifact_root: Path = Path("artifacts")
    files: list[Path] | None = None
    embedding_model: str = "text-embedding-3-small"
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    index: IndexConfig = Field(default_factory=IndexConfig)


class ExtractedDocument(BaseModel):
    doc_id: str
    path: str
    source_type: Literal["pdf", "md", "txt"]
    checksum: str
    text: str
    locator_hint: str | None = None


class DocumentRecord(BaseModel):
    doc_id: str
    path: str
    source_type: Literal["pdf", "md", "txt"]
    checksum: str
    chunk_count: int
    status: Literal["active", "deleted"] = "active"
    last_ingested_at: str = Field(default_factory=utc_now)


class ChunkLocator(BaseModel):
    start_char: int
    end_char: int


class ChunkRecord(BaseModel):
    chunk_id: str
    doc_id: str
    path: str
    source_type: Literal["pdf", "md", "txt"]
    chunk_index: int
    total_chunks: int
    text: str
    locator: ChunkLocator
    checksum: str
    status: Literal["active", "deleted"] = "active"


class DocStateEntry(BaseModel):
    doc_id: str
    path: str
    checksum: str
    source_type: Literal["pdf", "md", "txt"]
    status: Literal["active", "deleted"] = "active"
    active_chunk_ids: list[str] = Field(default_factory=list)
    last_ingested_at: str = Field(default_factory=utc_now)


class SnapshotManifest(BaseModel):
    snapshot_id: str
    created_at: str = Field(default_factory=utc_now)
    artifact_dir: str
    source_dir: str
    embedding_model: str
    vector_dim: int
    index_space: str
    index_m: int
    index_ef_construction: int
    document_count: int
    active_document_count: int
    chunk_count: int
    active_chunk_count: int
    previous_snapshot_id: str | None = None


class SnapshotPointer(BaseModel):
    snapshot_id: str
    manifest_path: str
    updated_at: str = Field(default_factory=utc_now)


class RetrieveRequest(BaseModel):
    query: str
    top_k: int = 4


class RetrieveHit(BaseModel):
    doc_id: str
    path: str
    source_type: Literal["pdf", "md", "txt"]
    chunk_index: int
    total_chunks: int
    text: str
    score: float
    locator: ChunkLocator


class RetrieveResponse(BaseModel):
    snapshot_id: str
    hits: list[RetrieveHit]


class DirectoryEntry(BaseModel):
    name: str
    path: str
    entry_type: Literal["file", "directory"]


class DirectoryListing(BaseModel):
    path: str
    entries: list[DirectoryEntry]


class ReadResult(BaseModel):
    path: str
    doc_id: str
    source_type: Literal["pdf", "md", "txt"]
    reconstructed_chunk_count: int
    text: str


class GrepMatch(BaseModel):
    line_number: int
    line_text: str


class GrepResult(BaseModel):
    path: str
    pattern: str
    match_count: int
    matches: list[GrepMatch]


class SearchChunksResult(BaseModel):
    snapshot_id: str
    top_k: int
    hits: list[RetrieveHit]


class EvidenceChunkRef(BaseModel):
    path: str
    chunk_index: int
    total_chunks: int
    doc_id: str | None = None
    reason: str | None = None


class EvidenceAssessment(BaseModel):
    mode: Literal["single_chunk", "reconstruct_docs"]
    approved_chunk: EvidenceChunkRef | None = None
    docs_to_read: list[str] = Field(default_factory=list)
    reason: str


class IngestResult(BaseModel):
    snapshot_id: str
    manifest_path: str
    artifact_dir: str
    document_count: int
    active_document_count: int
    chunk_count: int
    active_chunk_count: int
    added_docs: list[str] = Field(default_factory=list)
    updated_docs: list[str] = Field(default_factory=list)
    deleted_docs: list[str] = Field(default_factory=list)


class RetrieveArtifacts(BaseModel):
    snapshot_id: str
    manifest: SnapshotManifest
    chunk_map: dict[int, str]
    active_chunks: dict[str, ChunkRecord]


class JsonLineEnvelope(BaseModel):
    data: dict[str, Any]
