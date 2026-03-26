"""
BM25 키워드 검색 인덱스 모듈.
pickle로 인덱스를 영속화하며, 종목코드/금융 용어 exact match를 보장한다.
"""

import logging
import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

BM25_PATH = Path("qdrant_data/bm25_index.pkl")

# 금융 특화 불용어 (검색에 의미 없는 조사/접속사)
STOPWORDS = {
    "이", "가", "을", "를", "은", "는", "의", "에", "에서",
    "으로", "로", "과", "와", "및", "또는", "그리고", "하지만",
    "그러나", "따라서", "또한", "즉", "등", "것", "수", "있다",
}


class BM25Index:
    def __init__(self, corpus: list[str], point_ids: list[int]):
        """
        Args:
            corpus: 청크 텍스트 리스트.
            point_ids: 각 청크에 대응하는 Qdrant point ID.
        """
        self._point_ids = point_ids
        tokenized = [_tokenize(doc) for doc in corpus]
        self._bm25 = BM25Okapi(tokenized)

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        """
        BM25 점수 기반 검색.

        Args:
            query: 검색 쿼리.
            k: 반환할 최대 결과 수.

        Returns:
            (point_id, score) 튜플 리스트 (점수 내림차순).
        """
        tokens = _tokenize(query)
        scores = self._bm25.get_scores(tokens)

        # 점수와 point_id를 묶어 정렬
        scored = sorted(
            zip(self._point_ids, scores),
            key=lambda x: x[1],
            reverse=True,
        )
        return [(pid, score) for pid, score in scored[:k] if score > 0]


def build_index(corpus: list[str], point_ids: list[int]) -> BM25Index:
    """BM25 인덱스를 생성하고 저장한다."""
    index = BM25Index(corpus=corpus, point_ids=point_ids)
    BM25_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BM25_PATH, "wb") as f:
        pickle.dump(index, f)
    logger.info("[BM25] 인덱스 저장: %s (%d문서)", BM25_PATH, len(corpus))
    return index


def load_index() -> BM25Index:
    """저장된 BM25 인덱스를 로드한다."""
    if not BM25_PATH.exists():
        raise FileNotFoundError(
            f"BM25 인덱스가 없습니다: {BM25_PATH}\n"
            "먼저 `python src/indexer.py`를 실행하세요."
        )
    with open(BM25_PATH, "rb") as f:
        return pickle.load(f)


def _tokenize(text: str) -> list[str]:
    """
    금융 특화 토크나이저.
    - 종목코드(6자리 숫자) 보존
    - 한글 어절 단위 분리
    - 영어 단어 소문자화
    - 불용어 제거
    """
    # 종목코드는 별도 보존 (6자리 숫자)
    ticker_pattern = re.compile(r"\b\d{6}\b")
    tickers = ticker_pattern.findall(text)

    # 한글+영어+숫자만 남기고 분리
    tokens = re.findall(r"[가-힣]+|[a-zA-Z]+|\d+", text)
    tokens = [t.lower() if t.isascii() else t for t in tokens]
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]

    # 종목코드를 토큰 앞에 추가 (exact match 가중치 효과)
    return tickers + tokens
