from __future__ import annotations

from pathlib import Path

from app.core.models import SnapshotPointer
from app.storage.jsonl_store import JsonlStore


class ManifestStore:
    def __init__(self, json_store: JsonlStore | None = None) -> None:
        self.json_store = json_store or JsonlStore()

    def current_pointer_path(self, artifact_root: Path) -> Path:
        return artifact_root / "current.json"

    def write_pointer(self, artifact_root: Path, pointer: SnapshotPointer) -> Path:
        path = self.current_pointer_path(artifact_root)
        self.json_store.write_json(path, pointer.model_dump())
        return path

    def read_pointer(self, artifact_root: Path) -> SnapshotPointer | None:
        path = self.current_pointer_path(artifact_root)
        if not path.exists():
            return None
        payload = self.json_store.read_json(path)
        if not payload:
            return None
        return SnapshotPointer.model_validate(payload)
