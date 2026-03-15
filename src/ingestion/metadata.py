"""
메타데이터 파싱 모듈.
파일명 및 PDF 본문에서 종목코드, 날짜, 애널리스트명, 섹션 정보를 추출한다.
"""

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ReportMetadata:
    source: str
    ticker: str
    company_name: str
    date: str
    analyst: str


# 종목코드: 6자리 숫자
TICKER_PATTERN = re.compile(r"\b(\d{6})\b")

# 날짜: YYYYMMDD 또는 YYYY-MM-DD 또는 YYYY.MM.DD
DATE_PATTERN = re.compile(
    r"(\d{4})[-./]?(\d{2})[-./]?(\d{2})"
)

# 애널리스트: "홍길동 애널리스트" 또는 "담당: 홍길동"
ANALYST_PATTERN = re.compile(
    r"(?:담당|애널리스트|연구원|analyst)[:\s]*([가-힣]{2,4})"
    r"|([가-힣]{2,4})\s*(?:애널리스트|연구원)"
)

# 섹션 헤더 목록 (우선순위 순)
SECTION_HEADERS = [
    "투자의견",
    "목표주가",
    "실적전망",
    "실적 전망",
    "밸류에이션",
    "valuation",
    "리스크",
    "risk",
    "재무제표",
    "재무 제표",
    "사업개요",
    "사업 개요",
    "결론",
    "요약",
    "summary",
]

SECTION_PATTERN = re.compile(
    r"^\s*(" + "|".join(re.escape(h) for h in SECTION_HEADERS) + r")",
    re.IGNORECASE | re.MULTILINE,
)


def parse_metadata_from_filename(file_path: Path) -> ReportMetadata:
    """
    파일명에서 메타데이터를 파싱한다.
    파일명 형식: {ticker}_{company}_{date}_{title}.pdf
    """
    stem = file_path.stem
    parts = stem.split("_", maxsplit=3)

    ticker = _extract_ticker(stem)
    date = _extract_date(stem)

    return ReportMetadata(
        source=file_path.name,
        ticker=ticker or (parts[0] if parts else ""),
        company_name=parts[1] if len(parts) > 1 else "",
        date=date or (parts[2] if len(parts) > 2 else ""),
        analyst="",
    )


def enrich_metadata_from_text(metadata: ReportMetadata, first_page_text: str) -> ReportMetadata:
    """
    PDF 첫 페이지 텍스트로 메타데이터를 보완한다.

    Args:
        metadata: 파일명에서 파싱한 기본 메타데이터.
        first_page_text: 첫 번째 페이지 텍스트.

    Returns:
        보완된 ReportMetadata (불변 — 새 객체 반환).
    """
    analyst = _extract_analyst(first_page_text) or metadata.analyst
    ticker = metadata.ticker or _extract_ticker(first_page_text)
    date = metadata.date or _extract_date(first_page_text)

    return ReportMetadata(
        source=metadata.source,
        ticker=ticker,
        company_name=metadata.company_name,
        date=date,
        analyst=analyst,
    )


def detect_section(text: str) -> str:
    """텍스트 블록에서 섹션 헤더를 감지한다."""
    match = SECTION_PATTERN.search(text)
    if match:
        return match.group(1).strip()
    return ""


def _extract_ticker(text: str) -> str:
    match = TICKER_PATTERN.search(text)
    return match.group(1) if match else ""


def _extract_date(text: str) -> str:
    match = DATE_PATTERN.search(text)
    if match:
        year, month, day = match.group(1), match.group(2), match.group(3)
        return f"{year}-{month}-{day}"
    return ""


def _extract_analyst(text: str) -> str:
    match = ANALYST_PATTERN.search(text)
    if match:
        return (match.group(1) or match.group(2) or "").strip()
    return ""
