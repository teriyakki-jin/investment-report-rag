"""
Qdrant 벡터 스토어 모듈.
로컬 파일 기반(qdrant_data/)으로 운영되며, 메타데이터 필터링을 지원한다.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient

logger = logging.getLogger(__name__)
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    Query,
    Range,
    VectorParams,
)

from .embedder import EMBEDDING_DIM

COLLECTION_NAME = "financial_reports"
QDRANT_PATH = Path("qdrant_data")


@dataclass
class SearchResult:
    content: str
    metadata: dict
    score: float


def get_client() -> QdrantClient:
    """로컬 Qdrant 클라이언트를 반환한다."""
    QDRANT_PATH.mkdir(exist_ok=True)
    return QdrantClient(path=str(QDRANT_PATH))


def ensure_collection(client: QdrantClient) -> None:
    """컬렉션이 없으면 생성한다."""
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
        logger.info("[Qdrant] 컬렉션 생성: %s", COLLECTION_NAME)


def upsert_chunks(
    client: QdrantClient,
    chunks: list[dict],
    vectors: list[list[float]],
    id_offset: int = 0,
) -> None:
    """
    청크와 벡터를 Qdrant에 저장한다.

    Args:
        client: Qdrant 클라이언트.
        chunks: {"content": str, "metadata": dict} 형식의 청크 리스트.
        vectors: 각 청크에 대응하는 임베딩 벡터.
        id_offset: 포인트 ID 시작 오프셋 (기존 데이터와 충돌 방지).
    """
    if len(chunks) != len(vectors):
        raise ValueError(f"청크 수({len(chunks)})와 벡터 수({len(vectors)})가 불일치합니다.")

    points = [
        PointStruct(
            id=id_offset + i,
            vector=vector,
            payload={
                "content": chunk["content"],
                **chunk["metadata"],
            },
        )
        for i, (chunk, vector) in enumerate(zip(chunks, vectors))
    ]

    client.upsert(collection_name=COLLECTION_NAME, points=points)


def semantic_search(
    client: QdrantClient,
    query_vector: list[float],
    k: int = 10,
    ticker: str = "",
    date_from: str = "",
    date_to: str = "",
    section: str = "",
) -> list[SearchResult]:
    """
    의미론적 벡터 검색. 선택적 메타데이터 필터 지원.

    Args:
        client: Qdrant 클라이언트.
        query_vector: 쿼리 임베딩 벡터.
        k: 반환할 최대 결과 수.
        ticker: 종목코드 필터 (예: "005930").
        date_from: 날짜 범위 시작 (예: "2024-01-01").
        date_to: 날짜 범위 끝 (예: "2024-12-31").
        section: 섹션 필터 (예: "투자의견").

    Returns:
        SearchResult 리스트 (점수 내림차순).
    """
    query_filter = _build_filter(ticker=ticker, date_from=date_from, date_to=date_to, section=section)

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=k,
        query_filter=query_filter,
        with_payload=True,
    ).points

    return [
        SearchResult(
            content=r.payload.get("content", ""),
            metadata={key: val for key, val in r.payload.items() if key != "content"},
            score=r.score,
        )
        for r in results
    ]


def get_all_contents(client: QdrantClient, limit: int = 10000) -> list[tuple[int, str]]:
    """BM25 인덱스 구축을 위해 전체 청크 텍스트를 가져온다."""
    results, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        limit=limit,
        with_payload=True,
        with_vectors=False,
    )
    return [(int(r.id), r.payload.get("content", "")) for r in results]


def _build_filter(
    ticker: str = "",
    date_from: str = "",
    date_to: str = "",
    section: str = "",
) -> Filter | None:
    conditions = []

    if ticker:
        conditions.append(FieldCondition(key="ticker", match=MatchValue(value=ticker)))
    if section:
        conditions.append(FieldCondition(key="section", match=MatchValue(value=section)))
    if date_from or date_to:
        conditions.append(
            FieldCondition(
                key="date",
                range=Range(
                    gte=date_from or None,
                    lte=date_to or None,
                ),
            )
        )

    return Filter(must=conditions) if conditions else None
