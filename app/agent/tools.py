from __future__ import annotations

import ast
import json
from typing import Any

import httpx
from agents import function_tool

from app.agent.policy import assess_evidence as assess_evidence_policy
from app.agent.snapshot import SnapshotExplorer
from app.core.models import EvidenceChunkRef, SearchChunksResult


class RetrievalHttpClient:
    def __init__(self, base_url: str, top_k: int) -> None:
        self.base_url = base_url.rstrip("/")
        self.top_k = top_k

    async def search_chunks(self, query: str) -> SearchChunksResult:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{self.base_url}/retrieve",
                json={"query": query, "top_k": self.top_k},
            )
            response.raise_for_status()
        payload = response.json()
        payload["top_k"] = self.top_k
        return SearchChunksResult.model_validate(payload)


def build_agent_tools(retrieval_client: RetrievalHttpClient, snapshot_explorer: SnapshotExplorer) -> list[Any]:
    @function_tool
    async def search_chunks(query: str) -> dict[str, Any]:
        """Retrieve the top matching chunks for a query from the live retrieval service."""
        result = await retrieval_client.search_chunks(query)
        return result.model_dump()

    @function_tool
    def ls(path: str = "/") -> dict[str, Any]:
        """List directories or files available in the active snapshot."""
        return snapshot_explorer.list_path(path).model_dump()

    @function_tool
    def read(path: str) -> dict[str, Any]:
        """Read a document by reconstructing its full text from indexed chunks."""
        return snapshot_explorer.read(path).model_dump()

    @function_tool
    def grep(pattern: str, path: str) -> dict[str, Any]:
        """Search for a regex pattern inside a reconstructed document."""
        return snapshot_explorer.grep(pattern, path).model_dump()

    @function_tool
    def assess_evidence(query: str, candidate_chunks: list[EvidenceChunkRef]) -> dict[str, Any]:
        """Decide whether chunk evidence is sufficient or which documents must be reconstructed."""
        return assess_evidence_policy(query, candidate_chunks).model_dump()

    return [search_chunks, ls, read, grep, assess_evidence]


def parse_tool_output(output: Any) -> dict[str, Any] | None:
    if isinstance(output, dict):
        return output
    if isinstance(output, str):
        try:
            parsed = json.loads(output)
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(output)
            except (ValueError, SyntaxError):
                return None
        if isinstance(parsed, dict):
            return parsed
    return None
