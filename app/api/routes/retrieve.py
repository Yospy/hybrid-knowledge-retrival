from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.core.models import RetrieveRequest, RetrieveResponse


router = APIRouter()


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve(request_body: RetrieveRequest, request: Request) -> RetrieveResponse:
    service = request.app.state.retrieval_service
    try:
        return service.retrieve(request_body)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
