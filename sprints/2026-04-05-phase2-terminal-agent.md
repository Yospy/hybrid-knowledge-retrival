# Phase 2 Terminal Agent Sprint

## Scope

- Build a stateful terminal chat interface on top of the existing Phase 1 retrieval service.
- Use the OpenAI Agents SDK for tool-using agent orchestration and streamed answers.
- Expose only read-only tools for retrieval and local snapshot inspection.
- Preserve the existing `POST /retrieve` contract and keep the retrieval API boundary intact.

## Assumptions

- `OPENAI_API_KEY` is available in the environment.
- The terminal agent defaults to `gpt-5.1` unless `OPENAI_AGENT_MODEL` overrides it.
- The retrieval service is already running locally on `http://127.0.0.1:8000` unless overridden.
- Session persistence should survive CLI restarts via local SQLite.

## Architectural Decisions

- Keep the CLI as a thin client over the live retrieval HTTP route instead of importing retrieval logic directly.
- Use OpenAI Agents SDK sessions to persist multi-turn chat state locally in SQLite.
- Keep the tool surface explicit and read-only: `search_chunks`, `ls`, `read`, and `grep`.
- Stream only observable run activity in the terminal and suppress reasoning traces.
- Reconstruct full documents from the committed snapshot artifacts, not from the retrieval API.

## Tasks

1. Update sprint tracking and project configuration for the terminal agent dependencies and settings.
2. Add local snapshot exploration utilities for `ls`, `read`, and `grep`.
3. Add Agent SDK tool wrappers and the agent runtime over the live `/retrieve` route.
4. Build the terminal REPL with stateful sessions, slash commands, streamed answer output, and action trace rendering.
5. Add unit and integration tests for snapshot tools, stream buffering, trace summaries, and CLI flow.
6. Install dependencies, run verification, and review the diff for scope and side effects.

## Risks

- The Agents SDK event/item surface may differ slightly from the public docs and require implementation adjustments.
- Large `read` tool outputs can clutter terminal output if they are not summarized carefully.
- Stateful sessions can grow without bounds if turn history is never reset.

## Verification Strategy

- Unit test snapshot reconstruction and path listing behavior.
- Unit test streamed word/sentence buffering logic.
- Unit test trace rendering and tool-output summaries from synthetic events.
- Integration test the CLI runtime with mocked retrieval responses and mocked stream events.
- Run the full test suite and a compile check after dependency installation.
