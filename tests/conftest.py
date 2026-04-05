from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class FakeEmbeddingClient:
    def embed_texts(self, texts: Iterable[str], model: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            vectors.append(
                [
                    float(lower.count("oauth") + lower.count("redirect")),
                    float(lower.count("database") + lower.count("storage")),
                    float(lower.count("agent") + lower.count("tool")),
                    float(max(len(lower), 1)),
                ]
            )
        return vectors


@pytest.fixture
def fake_embedding_client() -> FakeEmbeddingClient:
    return FakeEmbeddingClient()
