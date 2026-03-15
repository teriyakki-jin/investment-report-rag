"""hybrid_search 및 관련 모듈 단위 테스트."""

from unittest.mock import MagicMock, patch

import pytest

from src.retrieval.bm25_index import BM25Index, _tokenize
from src.retrieval.hybrid_search import HybridResult, _rrf_fusion
from src.retrieval.vector_store import SearchResult


# --- _tokenize ---

def test_tokenize_preserves_ticker():
    tokens = _tokenize("삼성전자 005930 투자의견 매수")
    assert "005930" in tokens


def test_tokenize_removes_stopwords():
    tokens = _tokenize("이 종목은 매수 의견이다")
    assert "이" not in tokens
    assert "은" not in tokens


def test_tokenize_lowercases_english():
    tokens = _tokenize("PER Valuation")
    assert "per" in tokens
    assert "valuation" in tokens


def test_tokenize_filters_single_char():
    tokens = _tokenize("a 삼 테스트")
    # 단일 문자 제거
    assert "a" not in tokens


# --- BM25Index ---

def test_bm25_search_returns_results():
    corpus = [
        "삼성전자 005930 투자의견 매수 목표주가 10만원",
        "SK하이닉스 000660 반도체 실적 전망",
        "현대차 005380 전기차 전환 계획",
    ]
    index = BM25Index(corpus=corpus, point_ids=[0, 1, 2])
    results = index.search("삼성전자 투자의견", k=2)
    assert len(results) > 0
    assert results[0][0] == 0  # 삼성전자 문서가 1위


def test_bm25_search_ticker_exact_match():
    corpus = [
        "005930 삼성전자 매수",
        "000660 SK하이닉스 중립",
    ]
    index = BM25Index(corpus=corpus, point_ids=[10, 20])
    results = index.search("005930", k=2)
    assert results[0][0] == 10


def test_bm25_search_no_match_returns_empty():
    corpus = ["삼성전자 매수 의견"]
    index = BM25Index(corpus=corpus, point_ids=[0])
    results = index.search("xyz_nonexistent_query_abc", k=5)
    assert results == []


# --- _rrf_fusion ---

def make_search_result(content: str, score: float, source: str = "test.pdf") -> SearchResult:
    return SearchResult(
        content=content,
        metadata={"source": source, "ticker": "005930"},
        score=score,
    )


def test_rrf_fusion_returns_hybrid_results():
    semantic = [
        make_search_result("투자의견 매수", 0.9),
        make_search_result("목표주가 10만원", 0.8),
    ]
    bm25 = [(0, 5.0), (1, 3.0)]

    results = _rrf_fusion(semantic, bm25, alpha=0.7)
    assert len(results) > 0
    assert all(isinstance(r, HybridResult) for r in results)


def test_rrf_fusion_sorted_by_score():
    semantic = [
        make_search_result("높은 점수", 0.95, "a.pdf"),
        make_search_result("낮은 점수", 0.5, "b.pdf"),
    ]
    results = _rrf_fusion(semantic, [], alpha=1.0)
    scores = [r.rrf_score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_rrf_fusion_empty_inputs():
    results = _rrf_fusion([], [], alpha=0.7)
    assert results == []


# --- embedder (mock) ---

@patch("src.retrieval.embedder.get_client")
def test_embed_texts_empty(mock_client):
    from src.retrieval.embedder import embed_texts
    result = embed_texts([])
    assert result == []
    mock_client.assert_not_called()
