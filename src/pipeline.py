"""
Phase 1 메인 파이프라인.
크롤 → 다운로드 → 추출 → 메타데이터 → 청킹 → JSON 저장

Usage:
    python src/pipeline.py --ticker 005930 --limit 5
    python src/pipeline.py --pdf data/raw/myreport.pdf   # 단일 PDF 처리
"""

import argparse
import json
from pathlib import Path

from crawler.downloader import download_reports
from crawler.naver_crawler import fetch_report_links
from ingestion.chunker import chunk_pages
from ingestion.extractor import extract_pdf
from ingestion.metadata import enrich_metadata_from_text, parse_metadata_from_filename

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


def run_pipeline(ticker: str, limit: int) -> None:
    """전체 파이프라인을 실행한다."""
    print(f"\n[1/4] 리포트 링크 수집 (ticker={ticker or '전체'}, limit={limit})")
    links = fetch_report_links(ticker=ticker, limit=limit)
    print(f"  → {len(links)}건 수집")

    if not links:
        print("  수집된 링크가 없습니다. 종료합니다.")
        return

    print(f"\n[2/4] PDF 다운로드 → {RAW_DIR}/")
    pdf_paths = download_reports(links, output_dir=RAW_DIR)
    print(f"  → {len(pdf_paths)}건 저장")

    print(f"\n[3/4] 텍스트 추출 및 청킹 → {PROCESSED_DIR}/")
    total_chunks = 0
    for pdf_path in pdf_paths:
        count = process_single_pdf(pdf_path)
        total_chunks += count

    print(f"\n[완료] 총 {total_chunks}개 청크 생성 → {PROCESSED_DIR}/")


def process_single_pdf(pdf_path: Path) -> int:
    """
    단일 PDF를 처리해 청크 JSON으로 저장한다.

    Returns:
        생성된 청크 수.
    """
    try:
        pages = extract_pdf(pdf_path)
        metadata = parse_metadata_from_filename(pdf_path)

        if pages:
            metadata = enrich_metadata_from_text(metadata, pages[0].text)

        chunks = chunk_pages(pages, metadata)

        output_path = PROCESSED_DIR / f"{pdf_path.stem}.json"
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps([c.to_dict() for c in chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"  {pdf_path.name} → {len(chunks)}청크")
        return len(chunks)

    except Exception as e:
        print(f"  [WARN] 처리 실패 ({pdf_path.name}): {e}")
        return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 리포트 파이프라인 Phase 1")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ticker", default="", help="종목코드 (예: 005930)")
    group.add_argument("--pdf", type=Path, help="단일 PDF 파일 직접 처리")
    parser.add_argument("--limit", type=int, default=10, help="수집할 리포트 수 (기본값: 10)")
    args = parser.parse_args()

    if args.pdf:
        print(f"[단일 PDF 모드] {args.pdf}")
        count = process_single_pdf(args.pdf)
        print(f"[완료] {count}개 청크 생성")
    else:
        run_pipeline(ticker=args.ticker, limit=args.limit)


if __name__ == "__main__":
    main()
