from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes.retrieve import router as retrieve_router
from app.core.config import get_settings
from app.services.embeddings import OpenAIEmbeddingClient
from app.services.retrieval_service import RetrievalService
from app.storage.hnsw_index import HnswIndexManager
from app.storage.jsonl_store import JsonlStore
from app.storage.manifest import ManifestStore


def create_retrieval_service() -> RetrievalService:
    settings = get_settings()
    return RetrievalService(
        artifact_root=settings.artifacts_root,
        embedding_client=OpenAIEmbeddingClient(settings.openai_api_key),
        index_manager=HnswIndexManager(),
        json_store=JsonlStore(),
        manifest_store=ManifestStore(),
        index_space=settings.hnsw_space,
        ef_search=settings.hnsw_ef_search,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    service = create_retrieval_service()
    service.load()
    app.state.retrieval_service = service
    yield


app = FastAPI(title="Hybrid Knowledge Assistant", lifespan=lifespan)
app.include_router(retrieve_router)
