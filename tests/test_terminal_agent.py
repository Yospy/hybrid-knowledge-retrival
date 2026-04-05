from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console

from app.agent.policy import assess_evidence
from app.agent.snapshot import SnapshotExplorer
from app.agent.tools import parse_tool_output
from app.agent.runtime import TerminalAgentRuntime, build_grounded_turn_input
from app.cli.chat import AgentStreamRenderer, TerminalChatApp, WordStreamBuffer
from app.core.config import PROJECT_ROOT, get_settings
from app.core.models import EvidenceChunkRef, IngestConfig
from app.services.chunker import SemanticChunker
from app.services.document_loader import DocumentLoader
from app.services.ingest_service import IngestService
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


def write_nested_fixture_corpus(root: Path) -> None:
    docs = root / "docs"
    (docs / "guides").mkdir(parents=True, exist_ok=True)
    (docs / "guides" / "oauth.md").write_text(
        "# OAuth\n\n"
        "Redirect mismatch errors happen when callback URLs differ.\n"
        "Keep the redirect URI stable between settings and env.\n",
        encoding="utf-8",
    )
    (docs / "ops.txt").write_text("Operations runbook for the agent service.\n", encoding="utf-8")


def test_snapshot_explorer_lists_reads_and_greps(tmp_path: Path, fake_embedding_client) -> None:
    write_nested_fixture_corpus(tmp_path)
    artifact_root = tmp_path / "artifacts"
    build_ingest_service(fake_embedding_client).bootstrap(
        IngestConfig(source_dir=tmp_path / "docs", artifact_root=artifact_root)
    )

    explorer = SnapshotExplorer(artifact_root=artifact_root)

    root_listing = explorer.list_path("/")
    assert [entry.name for entry in root_listing.entries] == ["guides", "ops.txt"]

    nested_listing = explorer.list_path("guides")
    assert [entry.path for entry in nested_listing.entries] == ["guides/oauth.md"]

    read_result = explorer.read("guides/oauth.md")
    assert read_result.reconstructed_chunk_count >= 1
    assert "Redirect mismatch errors" in read_result.text

    grep_result = explorer.grep("redirect", "guides/oauth.md")
    assert grep_result.match_count == 2
    assert grep_result.matches[0].line_number == 3


def test_settings_use_project_root_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.chdir(PROJECT_ROOT / "app" / "cli")
    settings = get_settings()

    assert settings.artifacts_root == PROJECT_ROOT / "artifacts"
    assert settings.agent_session_db == PROJECT_ROOT / "artifacts" / "agent_sessions.sqlite"


def test_assess_evidence_policy_requires_reconstruction_for_repeated_docs() -> None:
    same_doc = [
        EvidenceChunkRef(path="report.pdf", chunk_index=0, total_chunks=20),
        EvidenceChunkRef(path="report.pdf", chunk_index=5, total_chunks=20),
    ]
    result = assess_evidence("summarize report", same_doc)
    assert result.mode == "reconstruct_docs"
    assert result.docs_to_read == ["report.pdf"]

    cross_doc_single = [
        EvidenceChunkRef(path="a.pdf", chunk_index=0, total_chunks=4),
        EvidenceChunkRef(path="b.pdf", chunk_index=1, total_chunks=5),
    ]
    result = assess_evidence("compare", cross_doc_single)
    assert result.mode == "single_chunk"
    assert result.docs_to_read == []

    one_chunk = [EvidenceChunkRef(path="single.pdf", chunk_index=2, total_chunks=7)]
    result = assess_evidence("fact", one_chunk)
    assert result.mode == "single_chunk"
    assert result.approved_chunk is not None
    assert result.approved_chunk.path == "single.pdf"


def test_word_stream_buffer_flushes_words_and_sentences() -> None:
    console = Console(record=True, width=100)
    buffer = WordStreamBuffer(console)

    buffer.push("Hello")
    assert console.export_text(clear=False) == ""

    buffer.push(" world")
    assert console.export_text(clear=False) == "Hello "

    buffer.push(". Next sentence")
    assert console.export_text(clear=False) == "Hello world. "

    buffer.finish()
    assert console.export_text(clear=False) == "Hello world. Next sentence"


def test_parse_tool_output_accepts_python_literal_strings() -> None:
    parsed = parse_tool_output("{'path': 'report.pdf', 'reconstructed_chunk_count': 20}")
    assert parsed == {"path": "report.pdf", "reconstructed_chunk_count": 20}


@dataclass
class FakeRuntime:
    events: list[object]
    final_output: str
    reset_called: bool = False
    delay_seconds: float = 0.0

    async def stream_query(self, query: str, event_handler):
        import asyncio

        if self.delay_seconds:
            await asyncio.sleep(self.delay_seconds)
        for event in self.events:
            await event_handler(event)
        return self.final_output

    async def reset_session(self) -> None:
        self.reset_called = True


def test_renderer_summarizes_tool_actions_and_answer() -> None:
    console = Console(record=True, width=120)
    renderer = AgentStreamRenderer(console)
    renderer.start_turn("agentic coding trends")

    tool_called = SimpleNamespace(
        type="run_item_stream_event",
        name="tool_called",
        item=SimpleNamespace(name="search_chunks", raw_item=SimpleNamespace(call_id="call_123")),
    )
    tool_output = SimpleNamespace(
        type="run_item_stream_event",
        name="tool_output",
        item=SimpleNamespace(
            raw_item={"call_id": "call_123"},
            output='{"hits":[{"path":"report.pdf","chunk_index":0},{"path":"report.pdf","chunk_index":4}]}',
        ),
    )
    assess_called = SimpleNamespace(
        type="run_item_stream_event",
        name="tool_called",
        item=SimpleNamespace(name="assess_evidence", raw_item=SimpleNamespace(call_id="call_456")),
    )
    assess_output = SimpleNamespace(
        type="run_item_stream_event",
        name="tool_output",
        item=SimpleNamespace(
            raw_item={"call_id": "call_456"},
            output='{"mode":"reconstruct_docs","docs_to_read":["report.pdf"],"reason":"need more than one chunk"}',
        ),
    )
    read_called = SimpleNamespace(
        type="run_item_stream_event",
        name="tool_called",
        item=SimpleNamespace(name="read", raw_item=SimpleNamespace(call_id="call_789")),
    )
    read_output = SimpleNamespace(
        type="run_item_stream_event",
        name="tool_output",
        item=SimpleNamespace(
            raw_item={"call_id": "call_789"},
            output='{"path":"report.pdf","reconstructed_chunk_count":20,"text":"full text"}',
        ),
    )
    answer_created = SimpleNamespace(
        type="run_item_stream_event",
        name="message_output_created",
        item=SimpleNamespace(),
    )
    raw_delta = SimpleNamespace(
        type="raw_response_event",
        data=SimpleNamespace(type="response.output_text.delta", delta="Answer with citations."),
    )

    import asyncio

    asyncio.run(renderer.handle_event(tool_called))
    asyncio.run(renderer.handle_event(tool_output))
    asyncio.run(renderer.handle_event(assess_called))
    asyncio.run(renderer.handle_event(assess_output))
    asyncio.run(renderer.handle_event(read_called))
    asyncio.run(renderer.handle_event(read_output))
    asyncio.run(renderer.handle_event(answer_created))
    asyncio.run(renderer.handle_event(raw_delta))
    renderer.finish("Answer with citations.")

    output = console.export_text()
    assert "tool search_chunks" in output
    assert "retrieved 2 chunks: report.pdf#0, report.pdf#4" in output
    assert "tool assess_evidence" in output
    assert "evidence requires reconstruction: report.pdf" in output
    assert "reconstructed report.pdf from 20 chunks" in output
    assert "Assistant:" in output
    assert "Answer with citations." in output
    assert "cited paths: report.pdf" in output


def test_terminal_chat_app_handles_reset_and_quit(monkeypatch: pytest.MonkeyPatch) -> None:
    console = Console(record=True, width=100)
    runtime = FakeRuntime(events=[], final_output="")
    app = TerminalChatApp(runtime, console=console)

    prompts = iter(["/reset", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(prompts))

    import asyncio

    asyncio.run(app.run())

    output = console.export_text()
    assert runtime.reset_called is True
    assert "session cleared" in output


def test_terminal_chat_app_does_not_echo_query_panel(monkeypatch: pytest.MonkeyPatch) -> None:
    console = Console(record=True, width=100)
    runtime = FakeRuntime(events=[], final_output="done", delay_seconds=0.3)
    app = TerminalChatApp(runtime, console=console)

    prompts = iter(["what is in the pdf?", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(prompts))

    import asyncio

    asyncio.run(app.run())

    output = console.export_text()
    assert "Query" not in output
    assert "Turn Summary" in output


def test_renderer_warns_when_answer_skips_grounding() -> None:
    console = Console(record=True, width=120)
    renderer = AgentStreamRenderer(console)
    renderer.start_turn("summarize the whole pdf")
    renderer.finish("Ungrounded answer")

    output = console.export_text()
    assert "warnings: answer was produced without current-turn retrieval" in output


class FakeStreamResult:
    def __init__(self) -> None:
        self.final_output = "done"

    async def stream_events(self):
        if False:
            yield None
        return


def test_runtime_uses_grounded_turn_input(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def fake_run_streamed(agent, input, session):
        captured["input"] = input
        captured["session"] = session
        return FakeStreamResult()

    monkeypatch.setattr("app.agent.runtime.Runner.run_streamed", fake_run_streamed)

    settings = get_settings().model_copy(
        update={
            "artifacts_root": tmp_path / "artifacts",
            "agent_session_db": tmp_path / "agent_sessions.sqlite",
            "retrieve_base_url": "http://127.0.0.1:8000",
        }
    )
    runtime = TerminalAgentRuntime(settings=settings, session_id="default")

    import asyncio

    asyncio.run(runtime.stream_query("what is in the pdf?", lambda event: None))

    grounded = captured["input"]
    assert isinstance(grounded, str)
    assert grounded == build_grounded_turn_input("what is in the pdf?")
