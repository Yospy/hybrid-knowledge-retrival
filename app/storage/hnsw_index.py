from __future__ import annotations

from pathlib import Path
from typing import Iterable

import hnswlib
import numpy as np


class HnswIndexManager:
    def create(
        self,
        vectors: Iterable[list[float]],
        labels: Iterable[int],
        output_path: Path,
        space: str,
        m: int,
        ef_construction: int,
    ) -> tuple[hnswlib.Index, int]:
        vectors_array = np.array(list(vectors), dtype=np.float32)
        labels_array = np.array(list(labels), dtype=np.int64)
        dim = int(vectors_array.shape[1]) if vectors_array.size else 0
        index = hnswlib.Index(space=space, dim=dim)
        capacity = max(len(labels_array), 1)
        index.init_index(max_elements=capacity, ef_construction=ef_construction, M=m)
        if len(labels_array):
            index.add_items(vectors_array, labels_array)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        index.save_index(str(output_path))
        return index, dim

    def load(self, index_path: Path, space: str, dim: int, max_elements: int) -> hnswlib.Index:
        index = hnswlib.Index(space=space, dim=dim)
        index.load_index(str(index_path), max_elements=max(max_elements, 1))
        return index

    def save(self, index: hnswlib.Index, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        index.save_index(str(output_path))

    def ensure_capacity(self, index: hnswlib.Index, target_elements: int) -> None:
        current = index.get_max_elements()
        if target_elements > current:
            index.resize_index(target_elements)

    def add_items(
        self,
        index: hnswlib.Index,
        vectors: Iterable[list[float]],
        labels: Iterable[int],
    ) -> None:
        vectors_array = np.array(list(vectors), dtype=np.float32)
        labels_array = np.array(list(labels), dtype=np.int64)
        if not len(labels_array):
            return
        self.ensure_capacity(index, index.get_current_count() + len(labels_array))
        index.add_items(vectors_array, labels_array)

    def mark_deleted(self, index: hnswlib.Index, labels: Iterable[int]) -> None:
        for label in labels:
            index.mark_deleted(int(label))

    def query(
        self,
        index: hnswlib.Index,
        vector: list[float],
        k: int,
    ) -> tuple[list[int], list[float]]:
        current_count = index.get_current_count()
        if current_count == 0 or k <= 0:
            return [], []
        labels, distances = index.knn_query(
            np.array([vector], dtype=np.float32),
            k=min(k, current_count),
        )
        return labels[0].tolist(), distances[0].tolist()
