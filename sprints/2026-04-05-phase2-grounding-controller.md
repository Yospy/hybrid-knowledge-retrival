# Phase 2 Grounding Controller Sprint

## Scope

- Make current-turn retrieval mandatory for grounded answers in the terminal agent.
- Add an evidence-assessment step that decides when chunk-only evidence is sufficient and when full-document reconstruction is required.
- Fix local artifact and session path resolution so `read`, `ls`, `grep`, and session state are stable regardless of launch directory.
- Improve terminal diagnostics so reconstruction decisions are visible and grounding failures are detectable.

## Assumptions

- `search_chunks` remains the only networked retrieval path and continues to call the live `/retrieve` route.
- A single chunk is sufficient evidence for chunk-only answers.
- More than one chunk from the same document requires reconstructing that document before answering.
- Multi-document answers may stay chunk-based only when they use one chunk per document.

## Architectural Decisions

- Keep the stateful SQLite session, but require fresh retrieval on every turn.
- Enforce the chunk-vs-reconstruct policy with a dedicated helper tool plus stronger runtime instructions.
- Keep reconstruction in the existing `read(path)` tool; do not create ad hoc chunk-looping behavior in the model.
- Resolve all local file-backed paths relative to the repository root to eliminate launch-directory drift.

## Tasks

1. Add project-root-based path resolution for artifacts and session DB defaults.
2. Add a structured evidence-assessment tool that decides `single_chunk` vs `reconstruct_docs`.
3. Update runtime prompting/input flow so each turn re-grounds with retrieval before answering.
4. Update terminal trace summaries to surface policy decisions, reconstruction counts, and missing-grounding warnings.
5. Add tests for path resolution, evidence-assessment decisions, repeated-session grounding, and renderer warnings.
6. Run verification and review the resulting behavior.

## Risks

- If the model ignores the helper tool, answers may still drift unless warning signals are strong.
- Repeated retrieval on every turn can add small latency compared to memory-only responses.
- Renderer logic can under-report reconstruction if SDK stream item shapes are not handled correctly.

## Verification Strategy

- Unit test evidence-assessment decisions for single-doc and multi-doc cases.
- Unit test repo-root path resolution independent of the current working directory.
- Integration test repeated prompts in the same SQLite session and assert fresh retrieval still occurs.
- Integration test terminal trace output for policy-tool results, reconstruction counts, and grounding warnings.
