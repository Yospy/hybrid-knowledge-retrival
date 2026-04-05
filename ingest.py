from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.core.config import get_settings
from app.core.models import ChunkingConfig, IndexConfig, IngestConfig
from app.services.chunker import SemanticChunker
from app.services.document_loader import DocumentLoader
from app.services.embeddings import OpenAIEmbeddingClient
from app.services.ingest_service import IngestService
from app.storage.hnsw_index import HnswIndexManager
from app.storage.jsonl_store import JsonlStore
from app.storage.manifest import ManifestStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build or update local retrieval artifacts.")
    parser.add_argument("--mode", choices=("bootstrap", "upsert"), default="upsert")
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--artifact-root")
    parser.add_argument("--embedding-model")
    parser.add_argument("--target-chars", type=int, default=1200)
    parser.add_argument("--max-chars", type=int, default=1800)
    parser.add_argument("--min-chars", type=int, default=400)
    parser.add_argument("--index-space")
    parser.add_argument("--index-m", type=int)
    parser.add_argument("--index-ef-construction", type=int)
    parser.add_argument("--index-ef-search", type=int)
    parser.add_argument("--files", nargs="*")
    return parser


def build_service(api_key: str) -> IngestService:
    return IngestService(
        loader=DocumentLoader(),
        chunker=SemanticChunker(),
        embedding_client=OpenAIEmbeddingClient(api_key),
        json_store=JsonlStore(),
        manifest_store=ManifestStore(),
        index_manager=HnswIndexManager(),
    )


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    settings = get_settings()

    config = IngestConfig(
        source_dir=Path(args.source_dir),
        artifact_root=Path(args.artifact_root) if args.artifact_root else settings.artifacts_root,
        files=[Path(item) for item in args.files] if args.files else None,
        embedding_model=args.embedding_model or settings.openai_embedding_model,
        chunking=ChunkingConfig(
            target_chars=args.target_chars,
            max_chars=args.max_chars,
            min_chars=args.min_chars,
        ),
        index=IndexConfig(
            space=args.index_space or settings.hnsw_space,
            m=args.index_m or settings.hnsw_m,
            ef_construction=args.index_ef_construction or settings.hnsw_ef_construction,
            ef_search=args.index_ef_search or settings.hnsw_ef_search,
        ),
    )

    service = build_service(settings.openai_api_key)
    if args.mode == "bootstrap":
        result = service.bootstrap(config)
    else:
        result = service.upsert(config)

    print(json.dumps(result.model_dump(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
