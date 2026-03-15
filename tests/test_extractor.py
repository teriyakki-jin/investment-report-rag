"""extractor 모듈 단위 테스트."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.ingestion.extractor import PageContent, _extract_text_pymupdf, extract_pdf


def test_page_content_to_plain_text_no_tables():
    page = PageContent(page_num=1, text="삼성전자 투자 리포트", tables=[])
    assert page.to_plain_text() == "삼성전자 투자 리포트"


def test_page_content_to_plain_text_with_table():
    page = PageContent(
        page_num=1,
        text="실적 요약",
        tables=[[["구분", "2024"], ["매출", "300조"]]]
    )
    result = page.to_plain_text()
    assert "실적 요약" in result
    assert "매출" in result
    assert "300조" in result


def test_page_content_to_plain_text_empty_table_cells():
    page = PageContent(
        page_num=1,
        text="요약",
        tables=[[["항목", None], [None, "값"]]]
    )
    result = page.to_plain_text()
    assert "항목" in result


def test_extract_pdf_file_not_found():
    with pytest.raises(FileNotFoundError):
        extract_pdf(Path("nonexistent.pdf"))


@patch("src.ingestion.extractor.fitz.open")
@patch("src.ingestion.extractor.pdfplumber.open")
def test_extract_pdf_returns_page_contents(mock_plumber, mock_fitz, tmp_path):
    # PyMuPDF 모킹
    mock_page = MagicMock()
    mock_page.get_text.return_value = [
        (0, 0, 100, 20, "투자의견: 매수\n", 0, 0)
    ]
    mock_doc = MagicMock()
    mock_doc.__iter__ = MagicMock(return_value=iter([mock_page]))
    mock_doc.__enter__ = MagicMock(return_value=mock_doc)
    mock_doc.__exit__ = MagicMock(return_value=False)
    mock_fitz.return_value = mock_doc

    # pdfplumber 모킹
    mock_plumber_page = MagicMock()
    mock_plumber_page.extract_tables.return_value = []
    mock_plumber_doc = MagicMock()
    mock_plumber_doc.pages = [mock_plumber_page]
    mock_plumber_doc.__enter__ = MagicMock(return_value=mock_plumber_doc)
    mock_plumber_doc.__exit__ = MagicMock(return_value=False)
    mock_plumber.return_value = mock_plumber_doc

    # 임시 PDF 파일 생성 (존재 여부만 확인)
    pdf_file = tmp_path / "test.pdf"
    pdf_file.write_bytes(b"%PDF-1.4")

    pages = extract_pdf(pdf_file)
    assert isinstance(pages, list)
