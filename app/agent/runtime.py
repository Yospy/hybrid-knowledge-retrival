from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Awaitable, Callable

from agents import Agent, Runner, SQLiteSession

from app.agent.snapshot import SnapshotExplorer
from app.agent.tools import RetrievalHttpClient, build_agent_tools
from app.core.config import Settings
from app.storage.jsonl_store import JsonlStore
from app.storage.manifest import ManifestStore


EventHandler = Callable[[Any], Awaitable[None]]


AGENT_INSTRUCTIONS = """You are a local document assistant operating over indexed documents.

Rules:
- Always begin by calling search_chunks for the user's request.
- Every answer must be grounded in tools from the current turn. Do not answer from prior session memory alone.
- After search_chunks, select the chunks you think you need and call assess_evidence before answering.
- If assess_evidence approves a single chunk, you may answer from that chunk directly.
- If assess_evidence returns reconstruct_docs, you must call read(path) for each listed document before answering.
- If a user asks for depth, a complete picture, a whole-document summary, or a detailed synthesis, you should usually end up in reconstruct_docs mode.
- After reconstructing a full document with read, prefer the reconstructed document as the primary source for the answer instead of answering only from a few retrieved chunks.
- Use grep for exact phrase or pattern verification.
- Use ls only to discover available paths.
- Keep tool usage read-only.
- Final answers must cite the source document paths you used.
- Be concise and factual.
"""


def build_grounded_turn_input(query: str) -> str:
    return (
        "Current-turn grounding requirements:\n"
        "1. Call search_chunks for this turn before answering.\n"
        "2. After search_chunks, call assess_evidence with the chunks you plan to rely on.\n"
        "3. If assess_evidence returns reconstruct_docs, call read(path) for each listed document before answering.\n"
        "4. Do not answer only from prior session memory.\n\n"
        f"User query: {query}"
    )


class TerminalAgentRuntime:
    def __init__(
        self,
        settings: Settings,
        session_id: str,
        session_db: Path | None = None,
    ) -> None:
        self.settings = settings
        self.session_db = (session_db or settings.agent_session_db).resolve()
        self.session_db.parent.mkdir(parents=True, exist_ok=True)
        self.session = SQLiteSession(session_id, str(self.session_db))
        self.snapshot_explorer = SnapshotExplorer(
            artifact_root=settings.artifacts_root,
            json_store=JsonlStore(),
            manifest_store=ManifestStore(),
        )
        self.retrieval_client = RetrievalHttpClient(
            base_url=settings.retrieve_base_url,
            top_k=settings.retrieve_top_k,
        )
        self.agent = Agent(
            name="Local VFS RAG Assistant",
            instructions=AGENT_INSTRUCTIONS,
            model=settings.openai_agent_model,
            tools=build_agent_tools(self.retrieval_client, self.snapshot_explorer),
        )

    async def stream_query(self, query: str, event_handler: EventHandler) -> str:
        result = Runner.run_streamed(
            self.agent,
            input=build_grounded_turn_input(query),
            session=self.session,
        )
        async for event in result.stream_events():
            await event_handler(event)
        final_output = result.final_output
        return final_output if isinstance(final_output, str) else str(final_output or "")

    async def reset_session(self) -> None:
        maybe_awaitable = self.session.clear_session()
        if inspect.isawaitable(maybe_awaitable):
            await maybe_awaitable
