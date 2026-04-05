from __future__ import annotations

from typing import Iterable

from openai import OpenAI


class OpenAIEmbeddingClient:
    def __init__(self, api_key: str) -> None:
        self.client = OpenAI(api_key=api_key)

    def embed_texts(self, texts: Iterable[str], model: str) -> list[list[float]]:
        inputs = list(texts)
        if not inputs:
            return []
        response = self.client.embeddings.create(model=model, input=inputs)
        return [item.embedding for item in response.data]
