from __future__ import annotations

import hashlib
from pathlib import Path

from pypdf import PdfReader

from app.core.models import ExtractedDocument


class UnsupportedDocumentError(ValueError):
    pass


class DocumentLoader:
    supported_suffixes = {".pdf", ".md", ".txt"}

    def load(self, source_dir: Path, file_path: Path) -> ExtractedDocument:
        resolved = file_path.resolve()
        rel_path = resolved.relative_to(source_dir.resolve()).as_posix()
        suffix = resolved.suffix.lower()
        if suffix not in self.supported_suffixes:
            raise UnsupportedDocumentError(f"Unsupported file type: {resolved.suffix}")

        if suffix == ".pdf":
            text = self._load_pdf(resolved)
            source_type = "pdf"
        else:
            text = resolved.read_text(encoding="utf-8")
            source_type = "md" if suffix == ".md" else "txt"

        checksum = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return ExtractedDocument(
            doc_id=rel_path,
            path=rel_path,
            source_type=source_type,
            checksum=checksum,
            text=text,
        )

    def _load_pdf(self, path: Path) -> str:
        reader = PdfReader(str(path))
        pages = [(page.extract_text() or "").strip("\n") for page in reader.pages]
        text = "\n\n".join(page for page in pages if page)
        if not text.strip():
            raise UnsupportedDocumentError(
                f"PDF does not contain extractable text and OCR is not supported: {path}"
            )
        return text
