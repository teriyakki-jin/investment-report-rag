"""
PDF 다운로드 모듈.
중복 방지(해시 기반), 파일명 정규화, 저장 경로 관리.
"""

import hashlib
import logging
import re
import time
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

from .naver_crawler import ReportLink

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
}

DOWNLOAD_DELAY = 1.5
CHUNK_SIZE = 8192
MAX_FILE_SIZE_MB = 50


def download_reports(
    links: list[ReportLink],
    output_dir: Path,
) -> list[Path]:
    """
    리포트 링크 목록을 순차 다운로드한다.

    Args:
        links: ReportLink 리스트.
        output_dir: PDF 저장 디렉토리.

    Returns:
        다운로드된 파일 경로 리스트 (중복/실패 제외).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    seen_hashes: set[str] = _load_existing_hashes(output_dir)

    for link in links:
        try:
            path = _download_single(link, output_dir, seen_hashes)
            if path:
                downloaded.append(path)
        except Exception as e:
            logger.warning("다운로드 실패: %s — %s", link.pdf_url, e)
        time.sleep(DOWNLOAD_DELAY)

    return downloaded


def _download_single(
    link: ReportLink,
    output_dir: Path,
    seen_hashes: set[str],
) -> Path | None:
    """단일 PDF를 다운로드한다. 중복이면 None 반환."""
    response = requests.get(link.pdf_url, headers=HEADERS, stream=True, timeout=30)
    response.raise_for_status()

    content_length = int(response.headers.get("Content-Length", 0))
    if content_length > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise ValueError(f"파일 크기 초과: {content_length / 1024 / 1024:.1f}MB")

    raw = b"".join(response.iter_content(chunk_size=CHUNK_SIZE))
    content_hash = hashlib.md5(raw).hexdigest()

    if content_hash in seen_hashes:
        logger.debug("중복 스킵: %s", link.title)
        return None

    filename = _normalize_filename(link)
    file_path = output_dir / filename

    # 동일 파일명 충돌 방지
    if file_path.exists():
        file_path = output_dir / f"{file_path.stem}_{content_hash[:6]}.pdf"

    file_path.write_bytes(raw)
    seen_hashes.add(content_hash)
    logger.info("저장: %s", file_path.name)

    return file_path


def _normalize_filename(link: ReportLink) -> str:
    """
    파일명을 정규화한다.
    형식: {ticker}_{company}_{date}_{title_prefix}.pdf
    """
    safe_company = re.sub(r"[^\w가-힣]", "", link.company_name)[:10]
    safe_title = re.sub(r"[^\w가-힣]", "", link.title)[:20]
    safe_date = re.sub(r"[^\d]", "", link.date)[:8]
    ticker = link.ticker or "unknown"

    name = f"{ticker}_{safe_company}_{safe_date}_{safe_title}.pdf"
    return name


def _load_existing_hashes(directory: Path) -> set[str]:
    """기존 PDF 파일의 MD5 해시를 로드해 중복 방지에 사용한다."""
    hashes: set[str] = set()
    for pdf_file in directory.glob("*.pdf"):
        try:
            content_hash = hashlib.md5(pdf_file.read_bytes()).hexdigest()
            hashes.add(content_hash)
        except OSError:
            pass
    return hashes
