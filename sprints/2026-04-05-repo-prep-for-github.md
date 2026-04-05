# Repo Prep for GitHub Sprint

## Scope

- Add a proper repository README for installation, ingestion, retrieval, and terminal-agent usage.
- Add a publish-safe environment template.
- Tighten ignore rules so local secrets, generated artifacts, session databases, and local input PDFs are not accidentally committed.
- Run validation checks and document any remaining publish constraints.

## Assumptions

- This project should be published as application code, not with personal or local document corpora.
- Local runtime artifacts and session state must stay out of version control.
- The current parent git root is outside this folder, so push preparation stops short of initializing or pushing a separate repo.

## Architectural Decisions

- Keep the runtime/document inputs local and untracked.
- Document the default workflow around `ingest.py`, the live `/retrieve` API, and `chat.py`.
- Add a minimal `.env.example` instead of exposing a real `.env`.

## Tasks

1. Add a README with overview, features, setup, usage, and project structure.
2. Add `.env.example` with non-secret defaults.
3. Update `.gitignore` to exclude local PDFs, session DBs, and CLI-local artifacts.
4. Run tests and compile checks.
5. Summarize any remaining git-root/push caveats.

## Risks

- Ignoring broad file patterns could hide legitimate sample assets if they are added later.
- The parent repo layout may still confuse `git add .` from the wrong directory.

## Verification Strategy

- Run the full pytest suite.
- Run compile checks for the app entrypoints.
- Review the resulting ignore rules and documented setup flow.
