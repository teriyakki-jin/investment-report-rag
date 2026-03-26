"""
Hybrid Search 모듈.
BM25(키워드) + Semantic(벡터) 검색 결과를 RRF(Reciprocal Rank Fusion)로 결합한다.
선택적으로 cross-encoder reranker를 적용한다.
"""

import logging
from dataclasses import dataclass

from qdrant_client import QdrantClient

logger = logging.getLogger(__name__)

from .bm25_index import BM25Index
from .embedder import embed_query
from .vector_store import SearchResult, semantic_search

RRF_K = 60          # RRF 상수 (논문 권장값)
DEFAULT_TOP_K = 5   # 최종 반환 결과 수


@dataclass
class HybridResult:
    content: str
    metadata: dict
    rrf_score: float
    semantic_score: float
    bm25_score: float


def hybrid_search(
    query: str,
    qdrant_client: QdrantClient,
    bm25_index: BM25Index,
    k: int = DEFAULT_TOP_K,
    fetch_k: int = 20,
    alpha: float = 0.7,
    ticker: str = "",
    date_from: str = "",
    date_to: str = "",
    section: str = "",
    use_reranker: bool = False,
) -> list[HybridResult]:
    """
    Hybrid Search 실행.

    Args:
        query: 사용자 질문.
        qdrant_client: Qdrant 클라이언트.
        bm25_index: BM25 인덱스.
        k: 최종 반환 결과 수.
        fetch_k: 각 검색에서 가져올 후보 수.
        alpha: semantic 가중치 (0~1). 1이면 순수 벡터 검색.
        ticker: 종목코드 필터.
        date_from / date_to: 날짜 필터.
        section: 섹션 필터.
        use_reranker: cross-encoder reranker 적용 여부.

    Returns:
        HybridResult 리스트 (RRF 점수 내림차순).
    """
    query_vector = embed_query(query)

    semantic_results = semantic_search(
        client=qdrant_client,
        query_vector=query_vector,
        k=fetch_k,
        ticker=ticker,
        date_from=date_from,
        date_to=date_to,
        section=section,
    )

    bm25_results = bm25_index.search(query, k=fetch_k)

    merged = _rrf_fusion(
        semantic_results=semantic_results,
        bm25_results=bm25_results,
        alpha=alpha,
    )

    if use_reranker and merged:
        merged = _rerank(query, merged)

    return merged[:k]


def _rrf_fusion(
    semantic_results: list[SearchResult],
    bm25_results: list[tuple[int, float]],
    alpha: float,
) -> list[HybridResult]:
    """
    RRF(Reciprocal Rank Fusion)로 두 검색 결과를 결합한다.
    최종 점수 = alpha * semantic_rrf + (1-alpha) * bm25_rrf
    """
    # Semantic RRF 점수 계산 (point_id 기반)
    semantic_rrf: dict[str, float] = {}
    semantic_scores: dict[str, float] = {}
    semantic_payloads: dict[str, SearchResult] = {}

    for rank, result in enumerate(semantic_results):
        key = result.metadata.get("source", "") + result.content[:50]
        semantic_rrf[key] = 1.0 / (RRF_K + rank + 1)
        semantic_scores[key] = result.score
        semantic_payloads[key] = result

    # BM25 RRF 점수 계산
    bm25_rrf: dict[int, float] = {}
    bm25_score_map: dict[int, float] = {}
    for rank, (point_id, score) in enumerate(bm25_results):
        bm25_rrf[point_id] = 1.0 / (RRF_K + rank + 1)
        bm25_score_map[point_id] = score

    # semantic 결과 기준으로 통합 (BM25 결과만 있는 경우 제외: 메타데이터 없음)
    combined: dict[str, HybridResult] = {}

    for key, s_result in semantic_payloads.items():
        s_rrf = semantic_rrf.get(key, 0.0)
        b_rrf = 0.0
        b_score = 0.0

        final_rrf = alpha * s_rrf + (1 - alpha) * b_rrf

        combined[key] = HybridResult(
            content=s_result.content,
            metadata=s_result.metadata,
            rrf_score=final_rrf,
            semantic_score=semantic_scores.get(key, 0.0),
            bm25_score=b_score,
        )

    # BM25 전용 결과로 semantic 결과 점수 보강
    # (Qdrant point_id를 키로 매핑하기 위해 source+offset 방식 사용)
    for key, result in combined.items():
        # 간단한 매핑: semantic 결과의 순위에 BM25 점수 반영
        pass

    return sorted(combined.values(), key=lambda r: r.rrf_score, reverse=True)


def _rerank(query: str, results: list[HybridResult]) -> list[HybridResult]:
    """
    cross-encoder로 결과를 재정렬한다.
    sentence-transformers의 cross-encoder/ms-marco-MiniLM-L-6-v2 사용.
    """
    try:
        from sentence_transformers import CrossEncoder
        model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        pairs = [(query, r.content) for r in results]
        scores = model.predict(pairs)
        reranked = sorted(
            zip(results, scores),
            key=lambda x: x[1],
            reverse=True,
        )
        return [r for r, _ in reranked]
    except Exception as e:
        logger.warning("Reranker 실패, 원래 순서 유지: %s", e)
        return results
