"""
RAG 체인 모듈.
검색(Phase 2) → 생성(Phase 3)을 하나의 인터페이스로 통합한다.
"""

from dataclasses import dataclass
from collections.abc import Generator

from qdrant_client import QdrantClient

from retrieval.bm25_index import BM25Index, load_index
from retrieval.hybrid_search import HybridResult, hybrid_search
from retrieval.vector_store import get_client as get_qdrant_client
from generation.generator import extract_sources, generate_answer, stream_answer
from generation.prompts import Persona


@dataclass
class RAGResponse:
    answer: str
    sources: list[str]
    retrieved_chunks: list[dict]


def build_chain() -> tuple[QdrantClient, BM25Index]:
    """Qdrant 클라이언트와 BM25 인덱스를 초기화해 반환한다."""
    qdrant = get_qdrant_client()
    bm25 = load_index()
    return qdrant, bm25


def run(
    query: str,
    qdrant_client: QdrantClient,
    bm25_index: BM25Index,
    persona: Persona = Persona.NEUTRAL,
    k: int = 5,
    ticker: str = "",
    date_from: str = "",
    date_to: str = "",
    section: str = "",
    use_reranker: bool = False,
) -> RAGResponse:
    """
    RAG 파이프라인 실행 (논스트리밍).

    Args:
        query: 사용자 질문.
        qdrant_client / bm25_index: build_chain()으로 초기화.
        persona: 투자 성향.
        k: 참조할 청크 수.
        ticker / date_from / date_to / section: 검색 필터.
        use_reranker: cross-encoder reranker 적용 여부.

    Returns:
        RAGResponse (answer + sources + raw chunks).
    """
    hybrid_results = hybrid_search(
        query=query,
        qdrant_client=qdrant_client,
        bm25_index=bm25_index,
        k=k,
        ticker=ticker,
        date_from=date_from,
        date_to=date_to,
        section=section,
        use_reranker=use_reranker,
    )

    search_dicts = _to_dicts(hybrid_results)
    answer = generate_answer(query=query, search_results=search_dicts, persona=persona)
    sources = extract_sources(search_dicts)

    return RAGResponse(answer=answer, sources=sources, retrieved_chunks=search_dicts)


def stream(
    query: str,
    qdrant_client: QdrantClient,
    bm25_index: BM25Index,
    persona: Persona = Persona.NEUTRAL,
    k: int = 5,
    ticker: str = "",
    date_from: str = "",
    date_to: str = "",
    section: str = "",
) -> Generator[str, None, None]:
    """
    RAG 파이프라인 스트리밍 실행 (Streamlit write_stream용).

    Yields:
        답변 텍스트 조각.
    """
    hybrid_results = hybrid_search(
        query=query,
        qdrant_client=qdrant_client,
        bm25_index=bm25_index,
        k=k,
        ticker=ticker,
        date_from=date_from,
        date_to=date_to,
    )

    search_dicts = _to_dicts(hybrid_results)
    yield from stream_answer(query=query, search_results=search_dicts, persona=persona)


def _to_dicts(results: list[HybridResult]) -> list[dict]:
    return [
        {"content": r.content, "metadata": r.metadata}
        for r in results
    ]
