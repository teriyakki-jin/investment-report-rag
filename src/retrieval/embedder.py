"""
OpenAI text-embedding-3-small 기반 임베딩 모듈.
배치 처리와 rate limit 대응을 포함한다.
"""

import logging
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

logger = logging.getLogger(__name__)

load_dotenv(Path(__file__).parent.parent.parent / ".env")

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536
BATCH_SIZE = 100
RETRY_DELAY = 5.0
MAX_RETRIES = 3

_client: OpenAI | None = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY 환경변수가 설정되지 않았습니다.")
        _client = OpenAI(api_key=api_key)
    return _client


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    텍스트 목록을 배치로 임베딩한다.

    Args:
        texts: 임베딩할 텍스트 리스트.

    Returns:
        각 텍스트에 대응하는 벡터 리스트 (dim=1536).
    """
    if not texts:
        return []

    all_vectors: list[list[float]] = []
    client = get_client()

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        vectors = _embed_batch_with_retry(client, batch)
        all_vectors.extend(vectors)

    return all_vectors


def embed_query(query: str) -> list[float]:
    """단일 쿼리를 임베딩한다."""
    results = embed_texts([query])
    return results[0]


def _embed_batch_with_retry(client: OpenAI, batch: list[str]) -> list[list[float]]:
    """배치 임베딩 (rate limit 시 재시도)."""
    for attempt in range(MAX_RETRIES):
        try:
            response = client.embeddings.create(
                input=batch,
                model=EMBEDDING_MODEL,
            )
            # 입력 순서대로 정렬 보장
            sorted_data = sorted(response.data, key=lambda d: d.index)
            return [d.embedding for d in sorted_data]
        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                raise RuntimeError(f"임베딩 실패 (배치 크기={len(batch)}): {e}") from e
            logger.warning("임베딩 재시도 %d/%d: %s", attempt + 1, MAX_RETRIES, e)
            time.sleep(RETRY_DELAY * (attempt + 1))

    return []  # unreachable
