from __future__ import annotations

from pathlib import Path

from app.core.models import ChunkRecord, RetrieveArtifacts, RetrieveRequest, RetrieveResponse, RetrieveHit, SnapshotManifest
from app.services.embeddings import OpenAIEmbeddingClient
from app.storage.hnsw_index import HnswIndexManager
from app.storage.jsonl_store import JsonlStore
from app.storage.manifest import ManifestStore


class RetrievalService:
    def __init__(
        self,
        artifact_root: Path,
        embedding_client: OpenAIEmbeddingClient,
        index_manager: HnswIndexManager,
        json_store: JsonlStore,
        manifest_store: ManifestStore,
        index_space: str,
        ef_search: int,
    ) -> None:
        self.artifact_root = artifact_root
        self.embedding_client = embedding_client
        self.index_manager = index_manager
        self.json_store = json_store
        self.manifest_store = manifest_store
        self.index_space = index_space
        self.ef_search = ef_search
        self._artifacts: RetrieveArtifacts | None = None
        self._index = None

    def load(self) -> None:
        pointer = self.manifest_store.read_pointer(self.artifact_root)
        if pointer is None:
            raise RuntimeError("No committed snapshot found. Run ingest.py first.")

        manifest_path = Path(pointer.manifest_path)
        manifest = SnapshotManifest.model_validate(self.json_store.read_json(manifest_path))
        snapshot_dir = manifest_path.parent
        chunk_map = {
            int(label): chunk_id
            for label, chunk_id in self.json_store.read_json(snapshot_dir / "chunk_map.json").items()
        }
        chunks = self.json_store.read_records(snapshot_dir / "chunks.jsonl", ChunkRecord)
        active_chunks = {chunk.chunk_id: chunk for chunk in chunks if chunk.status == "active"}
        max_elements = max(chunk_map.keys(), default=-1) + 1
        self._index = self.index_manager.load(
            snapshot_dir / "ann.index",
            space=manifest.index_space or self.index_space,
            dim=manifest.vector_dim,
            max_elements=max(max_elements, manifest.active_chunk_count),
        )
        self._index.set_ef(self.ef_search)
        self._artifacts = RetrieveArtifacts(
            snapshot_id=pointer.snapshot_id,
            manifest=manifest,
            chunk_map=chunk_map,
            active_chunks=active_chunks,
        )

    def retrieve(self, request: RetrieveRequest) -> RetrieveResponse:
        if self._artifacts is None or self._index is None:
            raise RuntimeError("Retrieval service is not loaded.")

        query_vector = self.embedding_client.embed_texts(
            [request.query],
            model=self._artifacts.manifest.embedding_model,
        )[0]
        labels, distances = self.index_manager.query(self._index, query_vector, request.top_k)
        hits: list[RetrieveHit] = []
        for label, distance in zip(labels, distances):
            chunk_id = self._artifacts.chunk_map.get(label)
            if chunk_id is None:
                continue
            chunk = self._artifacts.active_chunks.get(chunk_id)
            if chunk is None:
                continue
            hits.append(
                RetrieveHit(
                    doc_id=chunk.doc_id,
                    path=chunk.path,
                    source_type=chunk.source_type,
                    chunk_index=chunk.chunk_index,
                    total_chunks=chunk.total_chunks,
                    text=chunk.text,
                    score=1.0 - float(distance),
                    locator=chunk.locator,
                )
            )
            if len(hits) >= request.top_k:
                break
        return RetrieveResponse(snapshot_id=self._artifacts.snapshot_id, hits=hits)
