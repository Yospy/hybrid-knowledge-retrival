from __future__ import annotations

import re
from dataclasses import dataclass

from app.core.models import ChunkLocator, ChunkRecord, ChunkingConfig, ExtractedDocument


@dataclass
class Segment:
    text: str
    start: int
    end: int


class SemanticChunker:
    def chunk_document(
        self,
        document: ExtractedDocument,
        config: ChunkingConfig,
    ) -> list[ChunkRecord]:
        if not document.text:
            return []

        segments = self._segment_text(document.text, config.max_chars)
        chunks = self._merge_segments(segments, config)
        total_chunks = len(chunks)
        records: list[ChunkRecord] = []
        for index, segment in enumerate(chunks):
            chunk_id = f"{document.doc_id}::{document.checksum[:12]}::{index}"
            records.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    doc_id=document.doc_id,
                    path=document.path,
                    source_type=document.source_type,
                    chunk_index=index,
                    total_chunks=total_chunks,
                    text=segment.text,
                    locator=ChunkLocator(
                        start_char=segment.start,
                        end_char=segment.end,
                    ),
                    checksum=document.checksum,
                )
            )
        return records

    def _segment_text(self, text: str, max_chars: int) -> list[Segment]:
        blocks = self._split_blocks(text)
        segments: list[Segment] = []
        for block in blocks:
            if len(block.text) <= max_chars:
                segments.append(block)
            else:
                segments.extend(self._split_large_block(block, max_chars))
        return segments

    def _split_blocks(self, text: str) -> list[Segment]:
        pieces = re.split(r"(\n\s*\n+)", text)
        segments: list[Segment] = []
        cursor = 0
        for idx in range(0, len(pieces), 2):
            content = pieces[idx]
            separator = pieces[idx + 1] if idx + 1 < len(pieces) else ""
            block = content + separator
            if not block:
                continue
            start = cursor
            cursor += len(block)
            segments.append(Segment(text=block, start=start, end=cursor))
        if not segments:
            return [Segment(text=text, start=0, end=len(text))]
        return segments

    def _split_large_block(self, block: Segment, max_chars: int) -> list[Segment]:
        sentence_parts = re.split(r"(?<=[.!?])(\s+)", block.text)
        sentences: list[str] = []
        for idx in range(0, len(sentence_parts), 2):
            sentence = sentence_parts[idx]
            separator = sentence_parts[idx + 1] if idx + 1 < len(sentence_parts) else ""
            combined = sentence + separator
            if combined:
                sentences.append(combined)

        segments: list[Segment] = []
        cursor = block.start
        if not sentences:
            sentences = [block.text]

        current = ""
        current_start = cursor
        for sentence in sentences:
            if current and len(current) + len(sentence) > max_chars:
                end = current_start + len(current)
                segments.append(Segment(text=current, start=current_start, end=end))
                current = sentence
                current_start = end
            elif not current and len(sentence) > max_chars:
                for chunk in self._fixed_width_split(sentence, current_start, max_chars):
                    segments.append(chunk)
                current_start = segments[-1].end
                current = ""
            else:
                if not current:
                    current_start = cursor if not segments else segments[-1].end
                current += sentence
            cursor = current_start + len(current)

        if current:
            end = current_start + len(current)
            segments.append(Segment(text=current, start=current_start, end=end))
        return segments

    def _fixed_width_split(self, text: str, start: int, width: int) -> list[Segment]:
        segments: list[Segment] = []
        cursor = start
        offset = 0
        while offset < len(text):
            piece = text[offset : offset + width]
            end = cursor + len(piece)
            segments.append(Segment(text=piece, start=cursor, end=end))
            cursor = end
            offset += width
        return segments

    def _merge_segments(self, segments: list[Segment], config: ChunkingConfig) -> list[Segment]:
        merged: list[Segment] = []
        current: Segment | None = None
        for segment in segments:
            if current is None:
                current = segment
                continue

            if len(current.text) < config.min_chars and len(current.text) + len(segment.text) <= config.max_chars:
                current = Segment(
                    text=current.text + segment.text,
                    start=current.start,
                    end=segment.end,
                )
                continue

            if len(current.text) + len(segment.text) <= config.target_chars:
                current = Segment(
                    text=current.text + segment.text,
                    start=current.start,
                    end=segment.end,
                )
                continue

            merged.append(current)
            current = segment

        if current is not None:
            merged.append(current)
        return merged
