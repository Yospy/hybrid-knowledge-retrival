from __future__ import annotations

import asyncio
import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path
import sys
from typing import Any

if __package__ in {None, ""}:
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

from rich.console import Console
from rich.panel import Panel

from app.agent.runtime import TerminalAgentRuntime
from app.agent.tools import parse_tool_output
from app.core.config import Settings, get_settings


@dataclass
class TurnStats:
    tool_sequence: list[str] = field(default_factory=list)
    retrieved_hits: int = 0
    reconstructed_reads: list[tuple[str, int]] = field(default_factory=list)
    cited_paths: set[str] = field(default_factory=set)
    answer_started: bool = False
    tool_names_by_call_id: dict[str, str] = field(default_factory=dict)
    evidence_mode: str | None = None
    evidence_docs_to_read: list[str] = field(default_factory=list)
    grounding_warnings: list[str] = field(default_factory=list)


class WordStreamBuffer:
    def __init__(self, console: Console) -> None:
        self.console = console
        self.pending = ""

    def push(self, delta: str) -> None:
        self.pending += delta
        sentence_match = list(re.finditer(r".*?[.!?](?:\s+|$)", self.pending, flags=re.DOTALL))
        if sentence_match:
            flush_upto = sentence_match[-1].end()
            self._flush(flush_upto)
            return

        whitespace = max(self.pending.rfind(" "), self.pending.rfind("\n"), self.pending.rfind("\t"))
        if whitespace >= 0:
            self._flush(whitespace + 1)

    def finish(self) -> None:
        if self.pending:
            self.console.print(self.pending, end="")
            self.pending = ""

    def _flush(self, length: int) -> None:
        if length <= 0:
            return
        chunk = self.pending[:length]
        self.pending = self.pending[length:]
        if chunk:
            self.console.print(chunk, end="")


class ThinkingIndicator:
    def __init__(self, console: Console) -> None:
        self.console = console
        self._status: Any | None = None

    async def start(self) -> None:
        if self._status is not None:
            return
        self._status = self.console.status("Thinking", spinner="dots")
        self._status.start()

    async def stop(self) -> None:
        if self._status is None:
            return
        self._status.stop()
        self._status = None

    async def update(self, text: str) -> None:
        if self._status is None:
            return
        self._status.update(text, spinner="dots")


class AgentStreamRenderer:
    def __init__(self, console: Console) -> None:
        self.console = console
        self.stats = TurnStats()
        self.answer_buffer = WordStreamBuffer(console)
        self.thinking_indicator: ThinkingIndicator | None = None

    def attach_thinking_indicator(self, indicator: ThinkingIndicator | None) -> None:
        self.thinking_indicator = indicator

    def start_turn(self, query: str) -> None:
        del query
        self.stats = TurnStats()
        self.answer_buffer = WordStreamBuffer(self.console)

    async def handle_event(self, event: Any) -> None:
        event_type = getattr(event, "type", "")
        if event_type == "run_item_stream_event":
            await self._handle_run_item_event(event)
            return
        if event_type == "raw_response_event":
            await self._handle_raw_response_event(event)

    def finish(self, final_output: str) -> None:
        self.answer_buffer.finish()
        if final_output and not final_output.endswith("\n"):
            self.console.print()

        reconstructed = ", ".join(
            f"{path} ({count} chunks)" for path, count in self.stats.reconstructed_reads
        ) or "none"
        cited = ", ".join(sorted(self.stats.cited_paths)) or "none"
        tool_sequence = " -> ".join(self.stats.tool_sequence) or "none"
        footer = (
            f"tools: {tool_sequence}\n"
            f"retrieved hits: {self.stats.retrieved_hits}\n"
            f"evidence mode: {self.stats.evidence_mode or 'none'}\n"
            f"reconstructed: {reconstructed}\n"
            f"policy docs: {', '.join(self.stats.evidence_docs_to_read) or 'none'}\n"
            f"cited paths: {cited}"
        )
        if "search_chunks" not in self.stats.tool_sequence:
            self.stats.grounding_warnings.append("answer was produced without current-turn retrieval")
        if self.stats.retrieved_hits > 1 and "assess_evidence" not in self.stats.tool_sequence:
            self.stats.grounding_warnings.append("multiple retrieved chunks were returned without an evidence decision")
        if self.stats.evidence_mode == "reconstruct_docs":
            missing_reads = [
                path for path in self.stats.evidence_docs_to_read
                if path not in {entry[0] for entry in self.stats.reconstructed_reads}
            ]
            if missing_reads:
                self.stats.grounding_warnings.append(
                    f"policy required reconstruction but read was missing for: {', '.join(missing_reads)}"
                )

        if self.stats.grounding_warnings:
            footer = f"{footer}\nwarnings: {'; '.join(self.stats.grounding_warnings)}"
        border_style = "red" if self.stats.grounding_warnings else "green"
        self.console.print(Panel.fit(footer, title="Turn Summary", border_style=border_style))

    async def _handle_run_item_event(self, event: Any) -> None:
        name = getattr(event, "name", "")
        item = getattr(event, "item", None)
        if name == "tool_called":
            tool_name = self._extract_tool_name(item)
            call_id = self._extract_call_id(item)
            if call_id:
                self.stats.tool_names_by_call_id[call_id] = tool_name
            self.stats.tool_sequence.append(tool_name)
            self.console.print(f"[dim]tool {tool_name}[/dim]")
        elif name == "tool_output":
            tool_name = self._extract_tool_name(item)
            if tool_name == "unknown_tool":
                call_id = self._extract_call_id(item)
                if call_id:
                    tool_name = self.stats.tool_names_by_call_id.get(call_id, tool_name)
            payload = parse_tool_output(getattr(item, "output", None))
            self._render_tool_output(tool_name, payload)
        elif name == "message_output_created" and not self.stats.answer_started:
            await self._stop_thinking()
            self.stats.answer_started = True
            self.console.print("[bold green]Assistant[/bold green]: ", end="")

    async def _handle_raw_response_event(self, event: Any) -> None:
        data = getattr(event, "data", None)
        data_type = getattr(data, "type", "")
        if data_type in {"response.output_text.delta", "output_text_delta"}:
            delta = getattr(data, "delta", "")
            if delta:
                await self._stop_thinking()
                if not self.stats.answer_started:
                    self.stats.answer_started = True
                    self.console.print("[bold green]Assistant[/bold green]: ", end="")
                self.answer_buffer.push(delta)

    def _render_tool_output(self, tool_name: str, payload: dict[str, Any] | None) -> None:
        if not payload:
            self.console.print(f"[dim]{tool_name} completed[/dim]")
            return

        if tool_name == "search_chunks":
            hits = payload.get("hits", [])
            self.stats.retrieved_hits = len(hits)
            paths = []
            for hit in hits:
                path = hit.get("path")
                if path:
                    self.stats.cited_paths.add(path)
                    paths.append(f"{path}#{hit.get('chunk_index', '?')}")
            listed = ", ".join(paths) if paths else "none"
            self.console.print(f"[dim]retrieved {len(hits)} chunks: {listed}[/dim]")
            return

        if tool_name == "assess_evidence":
            mode = payload.get("mode", "unknown")
            self.stats.evidence_mode = mode
            docs_to_read = [str(path) for path in payload.get("docs_to_read", [])]
            self.stats.evidence_docs_to_read = docs_to_read
            approved_chunk = payload.get("approved_chunk")
            if mode == "single_chunk" and isinstance(approved_chunk, dict):
                path = approved_chunk.get("path", "?")
                index = approved_chunk.get("chunk_index", "?")
                self.stats.cited_paths.add(path)
                self.console.print(f"[dim]evidence approved single chunk: {path}#{index}[/dim]")
            elif mode == "reconstruct_docs":
                listed = ", ".join(docs_to_read) if docs_to_read else "none"
                self.console.print(f"[dim]evidence requires reconstruction: {listed}[/dim]")
            else:
                self.console.print(f"[dim]evidence mode: {mode}[/dim]")
            return

        if tool_name == "read":
            path = payload.get("path", "?")
            count = int(payload.get("reconstructed_chunk_count", 0))
            self.stats.reconstructed_reads.append((path, count))
            self.stats.cited_paths.add(path)
            self.console.print(f"[dim]reconstructed {path} from {count} chunks[/dim]")
            return

        if tool_name == "grep":
            path = payload.get("path", "?")
            match_count = int(payload.get("match_count", 0))
            self.stats.cited_paths.add(path)
            self.console.print(f"[dim]grep matched {match_count} lines in {path}[/dim]")
            return

        if tool_name == "ls":
            entries = payload.get("entries", [])
            self.console.print(f"[dim]ls returned {len(entries)} entries for {payload.get('path', '/')}[/dim]")
            return

        self.console.print(f"[dim]{tool_name} completed[/dim]")

    def _extract_tool_name(self, item: Any) -> str:
        for attr in ("name", "tool_name"):
            value = getattr(item, attr, None)
            if isinstance(value, str) and value:
                return value

        raw_item = getattr(item, "raw_item", None)
        for attr in ("name", "tool_name"):
            value = getattr(raw_item, attr, None)
            if isinstance(value, str) and value:
                return value
        return "unknown_tool"

    def _extract_call_id(self, item: Any) -> str | None:
        for candidate in (item, getattr(item, "raw_item", None)):
            if candidate is None:
                continue
            for attr in ("call_id", "id"):
                value = getattr(candidate, attr, None)
                if isinstance(value, str) and value:
                    return value
                if isinstance(candidate, dict):
                    mapped = candidate.get(attr)
                    if isinstance(mapped, str) and mapped:
                        return mapped
        return None

    async def _stop_thinking(self) -> None:
        if self.thinking_indicator is not None:
            await self.thinking_indicator.stop()
            self.thinking_indicator = None


class TerminalChatApp:
    def __init__(
        self,
        runtime: TerminalAgentRuntime,
        console: Console | None = None,
    ) -> None:
        self.runtime = runtime
        self.console = console or Console()
        self.renderer = AgentStreamRenderer(self.console)

    async def run(self) -> None:
        self.console.print("[bold cyan]Hybrid Knowledge Assistant[/bold cyan]")
        self.console.print("Commands: /help, /reset, /quit")
        while True:
            prompt = await asyncio.to_thread(input, "\n> ")
            query = prompt.strip()
            if not query:
                continue
            if query == "/quit":
                break
            if query == "/help":
                self.console.print("Ask a question. Use /reset to clear the saved chat session.")
                continue
            if query == "/reset":
                await self.runtime.reset_session()
                self.console.print("[green]session cleared[/green]")
                continue

            self.renderer.start_turn(query)
            indicator = ThinkingIndicator(self.console)
            self.renderer.attach_thinking_indicator(indicator)
            await indicator.start()
            final_output = await self.runtime.stream_query(query, self.renderer.handle_event)
            await indicator.stop()
            self.renderer.finish(final_output)


def build_runtime_from_settings(
    settings: Settings,
    session_id: str,
    session_db: Path | None = None,
) -> TerminalAgentRuntime:
    return TerminalAgentRuntime(settings=settings, session_id=session_id, session_db=session_db)


async def async_main() -> None:
    parser = argparse.ArgumentParser(description="Terminal chat interface for the hybrid knowledge assistant.")
    parser.add_argument("--base-url", default=None, help="Base URL for the live retrieval service.")
    parser.add_argument("--session-id", default="default", help="Persistent session identifier.")
    parser.add_argument("--session-db", default=None, help="Path to the SQLite session database.")
    args = parser.parse_args()

    settings = get_settings()
    if args.base_url:
        settings.retrieve_base_url = args.base_url
    session_db = Path(args.session_db) if args.session_db else None
    runtime = build_runtime_from_settings(settings, session_id=args.session_id, session_db=session_db)
    app = TerminalChatApp(runtime)
    await app.run()


def main() -> None:
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
