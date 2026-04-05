from __future__ import annotations

from collections import Counter

from app.core.models import EvidenceAssessment, EvidenceChunkRef


def assess_evidence(query: str, candidate_chunks: list[EvidenceChunkRef]) -> EvidenceAssessment:
    del query  # Query is accepted for future policy refinement; current policy is chunk-count based.

    if not candidate_chunks:
        return EvidenceAssessment(
            mode="reconstruct_docs",
            docs_to_read=[],
            reason="No evidence chunks were provided, so chunk-only answering is not permitted.",
        )

    if len(candidate_chunks) == 1:
        chunk = candidate_chunks[0]
        return EvidenceAssessment(
            mode="single_chunk",
            approved_chunk=chunk,
            docs_to_read=[],
            reason="Exactly one chunk is being used, so the answer may rely on that chunk directly.",
        )

    by_path = Counter(chunk.path for chunk in candidate_chunks)
    docs_to_read = sorted(path for path, count in by_path.items() if count > 1)
    if docs_to_read:
        return EvidenceAssessment(
            mode="reconstruct_docs",
            docs_to_read=docs_to_read,
            reason="More than one chunk from the same document is needed, so each repeated document must be reconstructed.",
        )

    return EvidenceAssessment(
        mode="single_chunk",
        approved_chunk=None,
        docs_to_read=[],
        reason="Only one chunk per document is being used, so full-document reconstruction is not required.",
    )
