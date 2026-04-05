from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from app.core.models import (
    ChunkRecord,
    DocumentRecord,
    DocStateEntry,
    IngestConfig,
    IngestResult,
    SnapshotManifest,
    SnapshotPointer,
)
from app.services.chunker import SemanticChunker
from app.services.document_loader import DocumentLoader
from app.services.embeddings import OpenAIEmbeddingClient
from app.storage.hnsw_index import HnswIndexManager
from app.storage.jsonl_store import JsonlStore
from app.storage.manifest import ManifestStore


@dataclass
class PreviousSnapshot:
    snapshot_id: str | None
    manifest_path: Path | None
    snapshot_dir: Path | None
    documents: list[DocumentRecord]
    chunks: list[ChunkRecord]
    doc_state: dict[str, DocStateEntry]
    chunk_map: dict[int, str]


class IngestService:
    def __init__(
        self,
        loader: DocumentLoader,
        chunker: SemanticChunker,
        embedding_client: OpenAIEmbeddingClient,
        json_store: JsonlStore,
        manifest_store: ManifestStore,
        index_manager: HnswIndexManager,
    ) -> None:
        self.loader = loader
        self.chunker = chunker
        self.embedding_client = embedding_client
        self.json_store = json_store
        self.manifest_store = manifest_store
        self.index_manager = index_manager

    def bootstrap(self, config: IngestConfig) -> IngestResult:
        return self._run(config=config, mode="bootstrap")

    def upsert(self, config: IngestConfig) -> IngestResult:
        return self._run(config=config, mode="upsert")

    def _run(self, config: IngestConfig, mode: str) -> IngestResult:
        source_dir = config.source_dir.resolve()
        artifact_root = config.artifact_root.resolve()
        artifact_root.mkdir(parents=True, exist_ok=True)
        files = self._resolve_files(source_dir, config.files)
        previous = self._load_previous_snapshot(artifact_root) if mode == "upsert" else PreviousSnapshot(
            snapshot_id=None,
            manifest_path=None,
            snapshot_dir=None,
            documents=[],
            chunks=[],
            doc_state={},
            chunk_map={},
        )

        extracted = [self.loader.load(source_dir, file_path) for file_path in files]

        active_previous = {
            doc_id: state for doc_id, state in previous.doc_state.items() if state.status == "active"
        }

        new_docs: list[str] = []
        updated_docs: list[str] = []
        deleted_docs: list[str] = []

        changed_docs = []
        for doc in extracted:
            prior = active_previous.get(doc.doc_id)
            if prior is None:
                new_docs.append(doc.doc_id)
                changed_docs.append(doc)
            elif prior.checksum != doc.checksum:
                updated_docs.append(doc.doc_id)
                changed_docs.append(doc)

        if mode == "bootstrap":
            changed_docs = extracted
            new_docs = [doc.doc_id for doc in extracted]
            updated_docs = []
            deleted_doc_ids: list[str] = []
        else:
            current_ids = {doc.doc_id for doc in extracted}
            deleted_doc_ids = sorted(set(active_previous) - current_ids)
            deleted_docs = deleted_doc_ids

        if previous.snapshot_dir is None and not changed_docs and not deleted_docs:
            raise ValueError("No supported documents were found to ingest.")

        new_chunk_records: list[ChunkRecord] = []
        new_document_records: list[DocumentRecord] = []
        for doc in changed_docs:
            chunk_records = self.chunker.chunk_document(doc, config.chunking)
            if not chunk_records:
                continue
            new_chunk_records.extend(chunk_records)
            new_document_records.append(
                DocumentRecord(
                    doc_id=doc.doc_id,
                    path=doc.path,
                    source_type=doc.source_type,
                    checksum=doc.checksum,
                    chunk_count=len(chunk_records),
                    status="active",
                )
            )

        if not new_chunk_records and previous.snapshot_dir is None:
            raise ValueError("No supported documents were found to ingest.")

        embeddings = self.embedding_client.embed_texts(
            (chunk.text for chunk in new_chunk_records),
            model=config.embedding_model,
        )
        if embeddings and len(embeddings) != len(new_chunk_records):
            raise ValueError("Embedding count does not match chunk count.")

        snapshot_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        snapshot_dir = artifact_root / snapshot_id
        if snapshot_dir.exists():
            shutil.rmtree(snapshot_dir)
        snapshot_dir.mkdir(parents=True, exist_ok=True)

        chunk_map = dict(previous.chunk_map)
        next_label = max(chunk_map.keys(), default=-1) + 1
        new_labels: list[int] = []
        for chunk in new_chunk_records:
            chunk_map[next_label] = chunk.chunk_id
            new_labels.append(next_label)
            next_label += 1

        inverse_chunk_map = {chunk_id: label for label, chunk_id in previous.chunk_map.items()}
        deleted_labels: list[int] = []
        for doc_id in updated_docs + deleted_docs:
            state = previous.doc_state.get(doc_id)
            if not state:
                continue
            for chunk_id in state.active_chunk_ids:
                label = inverse_chunk_map.get(chunk_id)
                if label is not None:
                    deleted_labels.append(label)

        document_records = list(previous.documents)
        chunk_records = list(previous.chunks)
        doc_state = dict(previous.doc_state)

        now = datetime.now(timezone.utc).isoformat()
        for doc_id in updated_docs + deleted_docs:
            if doc_id in doc_state:
                prior_state = doc_state[doc_id]
                doc_state[doc_id] = DocStateEntry(
                    doc_id=prior_state.doc_id,
                    path=prior_state.path,
                    checksum=prior_state.checksum,
                    source_type=prior_state.source_type,
                    status="deleted",
                    active_chunk_ids=[],
                    last_ingested_at=now,
                )
            for index, record in enumerate(document_records):
                if record.doc_id == doc_id and record.status == "active":
                    document_records[index] = record.model_copy(
                        update={"status": "deleted", "last_ingested_at": now}
                    )
            for index, record in enumerate(chunk_records):
                if record.doc_id == doc_id and record.status == "active":
                    chunk_records[index] = record.model_copy(update={"status": "deleted"})

        for doc_record in new_document_records:
            chunk_ids = [chunk.chunk_id for chunk in new_chunk_records if chunk.doc_id == doc_record.doc_id]
            doc_state[doc_record.doc_id] = DocStateEntry(
                doc_id=doc_record.doc_id,
                path=doc_record.path,
                checksum=doc_record.checksum,
                source_type=doc_record.source_type,
                status="active",
                active_chunk_ids=chunk_ids,
                last_ingested_at=now,
            )
            document_records.append(doc_record)

        for deleted_doc_id in deleted_docs:
            prior = active_previous[deleted_doc_id]
            doc_state[deleted_doc_id] = DocStateEntry(
                doc_id=prior.doc_id,
                path=prior.path,
                checksum=prior.checksum,
                source_type=prior.source_type,
                status="deleted",
                active_chunk_ids=[],
                last_ingested_at=now,
            )

        chunk_records.extend(new_chunk_records)

        index_path = snapshot_dir / "ann.index"
        vector_dim = 0
        if previous.snapshot_dir is None:
            index, vector_dim = self.index_manager.create(
                vectors=embeddings,
                labels=new_labels,
                output_path=index_path,
                space=config.index.space,
                m=config.index.m,
                ef_construction=config.index.ef_construction,
            )
            index.set_ef(config.index.ef_search)
            self.index_manager.save(index, index_path)
        else:
            previous_manifest = SnapshotManifest.model_validate(
                self.json_store.read_json(previous.manifest_path)
            )
            if previous_manifest.embedding_model != config.embedding_model:
                raise ValueError(
                    "Embedding model changed. Run a full bootstrap rebuild for this artifact root."
                )
            vector_dim = previous_manifest.vector_dim
            index = self.index_manager.load(
                index_path=previous.snapshot_dir / "ann.index",
                space=config.index.space,
                dim=vector_dim,
                max_elements=max(chunk_map.keys(), default=-1) + len(new_labels) + 1,
            )
            index.set_ef(config.index.ef_search)
            if deleted_labels:
                self.index_manager.mark_deleted(index, deleted_labels)
            if embeddings:
                self.index_manager.add_items(index, embeddings, new_labels)
            self.index_manager.save(index, index_path)

        if vector_dim == 0 and embeddings:
            vector_dim = len(embeddings[0])

        active_document_count = sum(1 for state in doc_state.values() if state.status == "active")
        active_chunk_ids = {
            chunk_id
            for state in doc_state.values()
            if state.status == "active"
            for chunk_id in state.active_chunk_ids
        }
        active_chunk_count = len(active_chunk_ids)

        manifest = SnapshotManifest(
            snapshot_id=snapshot_id,
            artifact_dir=str(snapshot_dir),
            source_dir=str(source_dir),
            embedding_model=config.embedding_model,
            vector_dim=vector_dim,
            index_space=config.index.space,
            index_m=config.index.m,
            index_ef_construction=config.index.ef_construction,
            document_count=len(document_records),
            active_document_count=active_document_count,
            chunk_count=len(chunk_records),
            active_chunk_count=active_chunk_count,
            previous_snapshot_id=previous.snapshot_id,
        )

        documents_path = snapshot_dir / "documents.jsonl"
        chunks_path = snapshot_dir / "chunks.jsonl"
        chunk_map_path = snapshot_dir / "chunk_map.json"
        doc_state_path = snapshot_dir / "doc_state.json"
        manifest_path = snapshot_dir / "manifest.json"

        self.json_store.write_records(documents_path, document_records)
        self.json_store.write_records(chunks_path, chunk_records)
        self.json_store.write_json(chunk_map_path, {str(k): v for k, v in chunk_map.items()})
        self.json_store.write_json(
            doc_state_path,
            {doc_id: state.model_dump() for doc_id, state in doc_state.items()},
        )
        self.json_store.write_json(manifest_path, manifest.model_dump())
        self.manifest_store.write_pointer(
            artifact_root,
            SnapshotPointer(snapshot_id=snapshot_id, manifest_path=str(manifest_path)),
        )

        return IngestResult(
            snapshot_id=snapshot_id,
            manifest_path=str(manifest_path),
            artifact_dir=str(snapshot_dir),
            document_count=len(document_records),
            active_document_count=active_document_count,
            chunk_count=len(chunk_records),
            active_chunk_count=active_chunk_count,
            added_docs=new_docs,
            updated_docs=updated_docs,
            deleted_docs=deleted_docs,
        )

    def _resolve_files(self, source_dir: Path, selected_files: list[Path] | None) -> list[Path]:
        if selected_files:
            paths = [path if path.is_absolute() else (source_dir / path) for path in selected_files]
        else:
            paths = []
            for suffix in ("*.pdf", "*.md", "*.txt"):
                paths.extend(source_dir.rglob(suffix))

        files = sorted({path.resolve() for path in paths if path.is_file()})
        return files

    def _load_previous_snapshot(self, artifact_root: Path) -> PreviousSnapshot:
        pointer = self.manifest_store.read_pointer(artifact_root)
        if pointer is None:
            return PreviousSnapshot(
                snapshot_id=None,
                manifest_path=None,
                snapshot_dir=None,
                documents=[],
                chunks=[],
                doc_state={},
                chunk_map={},
            )

        manifest_path = Path(pointer.manifest_path)
        snapshot_dir = manifest_path.parent
        documents = self.json_store.read_records(snapshot_dir / "documents.jsonl", DocumentRecord)
        chunks = self.json_store.read_records(snapshot_dir / "chunks.jsonl", ChunkRecord)
        chunk_map = {
            int(label): chunk_id
            for label, chunk_id in self.json_store.read_json(snapshot_dir / "chunk_map.json").items()
        }
        raw_doc_state = self.json_store.read_json(snapshot_dir / "doc_state.json")
        doc_state = {
            doc_id: DocStateEntry.model_validate(payload)
            for doc_id, payload in raw_doc_state.items()
        }
        return PreviousSnapshot(
            snapshot_id=pointer.snapshot_id,
            manifest_path=manifest_path,
            snapshot_dir=snapshot_dir,
            documents=documents,
            chunks=chunks,
            doc_state=doc_state,
            chunk_map=chunk_map,
        )
