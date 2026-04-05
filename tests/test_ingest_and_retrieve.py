from __future__ import annotations

import json
from pathlib import Path

from app.core.models import ChunkRecord, IngestConfig, RetrieveRequest
from app.services.chunker import SemanticChunker
from app.services.document_loader import DocumentLoader
from app.services.ingest_service import IngestService
from app.services.retrieval_service import RetrievalService
from app.storage.hnsw_index import HnswIndexManager
from app.storage.jsonl_store import JsonlStore
from app.storage.manifest import ManifestStore


def build_ingest_service(fake_embedding_client) -> IngestService:
    return IngestService(
        loader=DocumentLoader(),
        chunker=SemanticChunker(),
        embedding_client=fake_embedding_client,
        json_store=JsonlStore(),
        manifest_store=ManifestStore(),
        index_manager=HnswIndexManager(),
    )


def build_retrieval_service(tmp_path: Path, fake_embedding_client) -> RetrievalService:
    service = RetrievalService(
        artifact_root=tmp_path / "artifacts",
        embedding_client=fake_embedding_client,
        index_manager=HnswIndexManager(),
        json_store=JsonlStore(),
        manifest_store=ManifestStore(),
        index_space="cosine",
        ef_search=50,
    )
    service.load()
    return service


def write_fixture_corpus(root: Path) -> None:
    docs = root / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "oauth.md").write_text(
        "# OAuth\n\n"
        "OAuth redirect mismatch errors happen when callback URLs differ.\n\n"
        "Keep the redirect URI stable between app settings and environment config.\n",
        encoding="utf-8",
    )
    (docs / "database.txt").write_text(
        "Database storage maintenance and index compaction notes.\n",
        encoding="utf-8",
    )


def test_bootstrap_writes_snapshot_and_reconstructs_chunks(tmp_path: Path, fake_embedding_client) -> None:
    write_fixture_corpus(tmp_path)
    artifact_root = tmp_path / "artifacts"
    service = build_ingest_service(fake_embedding_client)

    result = service.bootstrap(
        IngestConfig(
            source_dir=tmp_path / "docs",
            artifact_root=artifact_root,
        )
    )

    snapshot_dir = Path(result.artifact_dir)
    assert (artifact_root / "current.json").exists()
    assert (snapshot_dir / "manifest.json").exists()
    assert (snapshot_dir / "ann.index").exists()

    chunks = JsonlStore().read_records(snapshot_dir / "chunks.jsonl", ChunkRecord)
    oauth_chunks = [chunk for chunk in chunks if chunk.doc_id == "oauth.md" and chunk.status == "active"]
    reconstructed = "".join(chunk.text for chunk in sorted(oauth_chunks, key=lambda item: item.chunk_index))
    original = (tmp_path / "docs" / "oauth.md").read_text(encoding="utf-8")
    assert reconstructed == original


def test_upsert_tombstones_deleted_docs_and_adds_new_docs(tmp_path: Path, fake_embedding_client) -> None:
    write_fixture_corpus(tmp_path)
    artifact_root = tmp_path / "artifacts"
    service = build_ingest_service(fake_embedding_client)

    service.bootstrap(IngestConfig(source_dir=tmp_path / "docs", artifact_root=artifact_root))

    (tmp_path / "docs" / "oauth.md").write_text(
        "# OAuth\n\nUpdated redirect mismatch guidance for agents.\n",
        encoding="utf-8",
    )
    (tmp_path / "docs" / "database.txt").unlink()
    (tmp_path / "docs" / "agent.txt").write_text(
        "Agent tool orchestration uses retrieve first, then inspect documents.\n",
        encoding="utf-8",
    )

    result = service.upsert(IngestConfig(source_dir=tmp_path / "docs", artifact_root=artifact_root))
    snapshot_dir = Path(result.artifact_dir)
    doc_state = JsonlStore().read_json(snapshot_dir / "doc_state.json")

    assert "oauth.md" in result.updated_docs
    assert "database.txt" in result.deleted_docs
    assert "agent.txt" in result.added_docs
    assert doc_state["database.txt"]["status"] == "deleted"
    assert doc_state["agent.txt"]["status"] == "active"


def test_retrieval_uses_active_snapshot(tmp_path: Path, fake_embedding_client) -> None:
    write_fixture_corpus(tmp_path)
    artifact_root = tmp_path / "artifacts"
    ingest_service = build_ingest_service(fake_embedding_client)
    ingest_service.bootstrap(IngestConfig(source_dir=tmp_path / "docs", artifact_root=artifact_root))

    retrieval_service = build_retrieval_service(tmp_path, fake_embedding_client)
    response = retrieval_service.retrieve(RetrieveRequest(query="oauth redirect mismatch", top_k=4))

    assert response.hits
    assert response.hits[0].path == "oauth.md"
    assert "redirect" in response.hits[0].text.lower()
