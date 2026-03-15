"""chunker 모듈 단위 테스트."""

import pytest

from src.ingestion.chunker import (
    MAX_CHUNK_CHARS,
    MIN_CHUNK_CHARS,
    Chunk,
    _merge_short_chunks,
    _split_long_text,
    chunk_pages,
)
from src.ingestion.extractor import PageContent
from src.ingestion.metadata import ReportMetadata


def make_metadata(**kwargs) -> ReportMetadata:
    defaults = dict(
        source="test.pdf",
        ticker="005930",
        company_name="삼성전자",
        date="2024-03-15",
        analyst="홍길동",
    )
    return ReportMetadata(**{**defaults, **kwargs})


def make_page(page_num: int, text: str) -> PageContent:
    return PageContent(page_num=page_num, text=text, tables=[])


# --- chunk_pages ---

def test_chunk_pages_basic():
    pages = [make_page(1, "투자의견: 매수\n목표주가 10만원\n이유: 성장 기대")]
    meta = make_metadata()
    chunks = chunk_pages(pages, meta)
    assert len(chunks) > 0
    assert all(isinstance(c, Chunk) for c in chunks)


def test_chunk_pages_metadata_preserved():
    pages = [make_page(1, "투자의견: 매수")]
    meta = make_metadata()
    chunks = chunk_pages(pages, meta)
    for chunk in chunks:
        assert chunk.metadata["ticker"] == "005930"
        assert chunk.metadata["source"] == "test.pdf"
        assert chunk.metadata["analyst"] == "홍길동"


def test_chunk_pages_empty_pages():
    chunks = chunk_pages([], make_metadata())
    assert chunks == []


def test_chunk_pages_section_detected():
    text = "서론 텍스트\n\n투자의견\n매수 의견을 유지합니다."
    pages = [make_page(1, text)]
    chunks = chunk_pages(pages, make_metadata())
    sections = [c.metadata["section"] for c in chunks]
    assert "투자의견" in sections


def test_chunk_to_dict_structure():
    pages = [make_page(1, "투자의견: 매수")]
    chunks = chunk_pages(pages, make_metadata())
    for chunk in chunks:
        d = chunk.to_dict()
        assert "content" in d
        assert "metadata" in d
        assert "source" in d["metadata"]


# --- _merge_short_chunks ---

def test_merge_short_chunks_merges_same_section():
    chunks = [
        ("투자의견", 1, "짧"),
        ("투자의견", 1, "은 텍스트"),
    ]
    merged = _merge_short_chunks(chunks)
    assert len(merged) == 1
    assert "짧" in merged[0][2]
    assert "텍스트" in merged[0][2]


def test_merge_short_chunks_keeps_different_sections():
    chunks = [
        ("투자의견", 1, "짧"),
        ("밸류에이션", 2, "다른 섹션"),
    ]
    merged = _merge_short_chunks(chunks)
    assert len(merged) == 2


def test_merge_short_chunks_empty():
    assert _merge_short_chunks([]) == []


# --- _split_long_text ---

def test_split_long_text_short_returns_as_is():
    text = "짧은 텍스트"
    result = _split_long_text(text, MAX_CHUNK_CHARS)
    assert result == [text]


def test_split_long_text_splits_by_paragraph():
    long_text = ("A" * 500 + "\n\n") * 5
    result = _split_long_text(long_text, MAX_CHUNK_CHARS)
    assert len(result) > 1
    for chunk in result:
        assert len(chunk) <= MAX_CHUNK_CHARS + 100  # 약간의 여유


def test_split_long_text_no_empty_chunks():
    long_text = "문장입니다. " * 300
    result = _split_long_text(long_text, MAX_CHUNK_CHARS)
    assert all(c.strip() for c in result)
