from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

from app.core.models import (
    ChunkRecord,
    DirectoryEntry,
    DirectoryListing,
    DocumentRecord,
    GrepMatch,
    GrepResult,
    ReadResult,
    SnapshotManifest,
)
from app.storage.jsonl_store import JsonlStore
from app.storage.manifest import ManifestStore


class SnapshotExplorer:
    def __init__(
        self,
        artifact_root,
        json_store: JsonlStore | None = None,
        manifest_store: ManifestStore | None = None,
    ) -> None:
        self.artifact_root = artifact_root
        self.json_store = json_store or JsonlStore()
        self.manifest_store = manifest_store or ManifestStore(self.json_store)

    def list_path(self, path: str = "/") -> DirectoryListing:
        normalized = self._normalize_dir_path(path)
        documents, _ = self._load_active_records()
        prefix = "" if normalized == "/" else normalized.strip("/") + "/"
        entries: dict[tuple[str, str], DirectoryEntry] = {}

        for document in documents:
            doc_path = document.path.strip("/")
            if normalized != "/" and not doc_path.startswith(prefix):
                continue

            remainder = doc_path if normalized == "/" else doc_path[len(prefix) :]
            if not remainder:
                continue

            head, _, tail = remainder.partition("/")
            entry_path = head if normalized == "/" else f"{normalized.strip('/')}/{head}"
            if tail:
                key = (entry_path, "directory")
                entries[key] = DirectoryEntry(
                    name=head,
                    path=entry_path,
                    entry_type="directory",
                )
            else:
                key = (entry_path, "file")
                entries[key] = DirectoryEntry(
                    name=head,
                    path=entry_path,
                    entry_type="file",
                )

        if normalized != "/" and not entries and not self._path_exists(normalized, documents):
            raise FileNotFoundError(f"No directory found for path '{path}'.")

        return DirectoryListing(
            path=normalized,
            entries=sorted(entries.values(), key=lambda entry: (entry.entry_type, entry.name)),
        )

    def read(self, path: str) -> ReadResult:
        normalized = self._normalize_file_path(path)
        documents, chunks = self._load_active_records()
        document = next((record for record in documents if record.path == normalized), None)
        if document is None:
            raise FileNotFoundError(f"No document found for path '{path}'.")

        doc_chunks = sorted(
            (chunk for chunk in chunks if chunk.path == normalized),
            key=lambda chunk: chunk.chunk_index,
        )
        if not doc_chunks:
            raise FileNotFoundError(f"No chunks found for path '{path}'.")

        return ReadResult(
            path=document.path,
            doc_id=document.doc_id,
            source_type=document.source_type,
            reconstructed_chunk_count=len(doc_chunks),
            text="".join(chunk.text for chunk in doc_chunks),
        )

    def grep(self, pattern: str, path: str) -> GrepResult:
        compiled = re.compile(pattern, re.IGNORECASE)
        read_result = self.read(path)
        matches: list[GrepMatch] = []
        for line_number, line_text in enumerate(read_result.text.splitlines(), start=1):
            if compiled.search(line_text):
                matches.append(GrepMatch(line_number=line_number, line_text=line_text))
        return GrepResult(
            path=read_result.path,
            pattern=pattern,
            match_count=len(matches),
            matches=matches,
        )

    def current_manifest(self) -> SnapshotManifest:
        pointer = self.manifest_store.read_pointer(self.artifact_root)
        if pointer is None:
            raise RuntimeError("No committed snapshot found. Run ingest.py first.")
        return SnapshotManifest.model_validate(self.json_store.read_json(pointer.manifest_path))

    def _load_active_records(self) -> tuple[list[DocumentRecord], list[ChunkRecord]]:
        pointer = self.manifest_store.read_pointer(self.artifact_root)
        if pointer is None:
            raise RuntimeError("No committed snapshot found. Run ingest.py first.")

        snapshot_dir = Path(pointer.manifest_path).parent
        documents = [
            record
            for record in self.json_store.read_records(snapshot_dir / "documents.jsonl", DocumentRecord)
            if record.status == "active"
        ]
        chunks = [
            record
            for record in self.json_store.read_records(snapshot_dir / "chunks.jsonl", ChunkRecord)
            if record.status == "active"
        ]
        return documents, chunks

    def _path_exists(self, normalized: str, documents: list[DocumentRecord]) -> bool:
        prefix = normalized.strip("/") + "/"
        return any(doc.path == normalized or doc.path.startswith(prefix) for doc in documents)

    def _normalize_dir_path(self, path: str) -> str:
        candidate = path.strip() or "/"
        if candidate == "/":
            return "/"
        return str(PurePosixPath(candidate.strip("/")))

    def _normalize_file_path(self, path: str) -> str:
        candidate = path.strip()
        if not candidate or candidate == "/":
            raise FileNotFoundError("A file path is required.")
        return str(PurePosixPath(candidate.strip("/")))
