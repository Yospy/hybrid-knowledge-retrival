from __future__ import annotations

from pathlib import Path

import pytest
from pypdf import PdfWriter

from app.services.document_loader import DocumentLoader, UnsupportedDocumentError


def test_blank_pdf_is_rejected(tmp_path: Path) -> None:
    pdf_path = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    with pdf_path.open("wb") as handle:
        writer.write(handle)

    loader = DocumentLoader()
    with pytest.raises(UnsupportedDocumentError):
        loader.load(tmp_path, pdf_path)
