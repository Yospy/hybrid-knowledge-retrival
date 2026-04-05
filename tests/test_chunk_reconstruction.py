from __future__ import annotations

from app.core.models import ChunkingConfig, ExtractedDocument
from app.services.chunker import SemanticChunker


def test_semantic_chunking_reconstructs_exact_text() -> None:
    text = (
        "# OAuth\n\n"
        "Redirect mismatches happen when callback URLs drift.\n\n"
        "Keep environment settings aligned.\n\n"
        "This paragraph is intentionally longer so the chunker has to merge "
        "and split content while preserving exact reconstruction."
    )
    document = ExtractedDocument(
        doc_id="docs/oauth.md",
        path="docs/oauth.md",
        source_type="md",
        checksum="abc123",
        text=text,
    )

    chunker = SemanticChunker()
    chunks = chunker.chunk_document(
        document,
        ChunkingConfig(target_chars=90, max_chars=120, min_chars=40),
    )

    reconstructed = "".join(chunk.text for chunk in chunks)
    assert reconstructed == text
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
