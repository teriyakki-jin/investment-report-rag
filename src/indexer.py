"""
Phase 2 인덱서 CLI.
data/processed/*.json → 임베딩 → Qdrant + BM25 인덱스 저장

Usage:
    python src/indexer.py                      # 전체 processed JSON 인덱싱
    python src/indexer.py --file 005930.json   # 단일 파일 인덱싱
    python src/indexer.py --rebuild-bm25       # BM25만 재빌드
"""

import argparse
import json
from pathlib import Path

from retrieval.bm25_index import build_index, load_index
from retrieval.embedder import embed_texts
from retrieval.vector_store import ensure_collection, get_all_contents, get_client, upsert_chunks

PROCESSED_DIR = Path("data/processed")
BATCH_SIZE = 50  # 임베딩 API 배치 크기


def index_all(pattern: str = "*.json") -> None:
    """processed 디렉토리의 모든 JSON 파일을 인덱싱한다."""
    json_files = list(PROCESSED_DIR.glob(pattern))
    if not json_files:
        print(f"[!] {PROCESSED_DIR}에 JSON 파일이 없습니다. pipeline.py를 먼저 실행하세요.")
        return

    client = get_client()
    ensure_collection(client)

    # 기존 포인트 수 확인 (ID 오프셋용)
    collection_info = client.get_collection(collection_name="financial_reports")
    id_offset = collection_info.points_count

    total_chunks = 0
    for json_file in json_files:
        count = _index_file(json_file, client, id_offset=id_offset + total_chunks)
        total_chunks += count

    print(f"\n[완료] 총 {total_chunks}개 청크 → Qdrant 저장")

    print("\n[BM25] 인덱스 빌드 중...")
    _rebuild_bm25(client)


def _index_file(json_file: Path, client, id_offset: int) -> int:
    """단일 JSON 파일을 읽어 임베딩 후 Qdrant에 저장한다."""
    try:
        chunks = json.loads(json_file.read_text(encoding="utf-8"))
        if not chunks:
            return 0

        texts = [c["content"] for c in chunks]
        print(f"  임베딩 중: {json_file.name} ({len(texts)}청크)...")

        vectors = embed_texts(texts)
        upsert_chunks(client, chunks, vectors, id_offset=id_offset)
        print(f"  → 저장 완료: {json_file.name}")
        return len(chunks)

    except Exception as e:
        print(f"  [WARN] 인덱싱 실패 ({json_file.name}): {e}")
        return 0


def _rebuild_bm25(client) -> None:
    """Qdrant에서 전체 청크를 읽어 BM25 인덱스를 재빌드한다."""
    print("  Qdrant에서 전체 청크 로드 중...")
    id_content_pairs = get_all_contents(client)
    if not id_content_pairs:
        print("  [!] 인덱싱된 청크가 없습니다.")
        return

    point_ids = [pid for pid, _ in id_content_pairs]
    corpus = [text for _, text in id_content_pairs]
    build_index(corpus=corpus, point_ids=point_ids)
    print(f"  BM25 인덱스 완료 ({len(corpus)}문서)")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 리포트 인덱서 Phase 2")
    parser.add_argument("--file", type=str, default="", help="단일 JSON 파일명 (예: 005930.json)")
    parser.add_argument("--rebuild-bm25", action="store_true", help="BM25 인덱스만 재빌드")
    args = parser.parse_args()

    if args.rebuild_bm25:
        client = get_client()
        _rebuild_bm25(client)
    elif args.file:
        client = get_client()
        ensure_collection(client)
        _index_file(PROCESSED_DIR / args.file, client, id_offset=0)
        _rebuild_bm25(client)
    else:
        index_all()


if __name__ == "__main__":
    main()
