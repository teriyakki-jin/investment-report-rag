"""
네이버 금융 리서치 센터 PDF 링크 수집기.
종목코드 또는 전체 리포트 목록에서 다운로드 URL을 추출한다.
"""

import re
import time
from dataclasses import dataclass

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://finance.naver.com"
RESEARCH_URL = f"{BASE_URL}/research/company_list.naver"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Referer": BASE_URL,
}

REQUEST_DELAY = 1.0  # 서버 부하 방지 (초)


@dataclass
class ReportLink:
    title: str
    ticker: str
    company_name: str
    date: str
    analyst: str
    pdf_url: str


def fetch_report_links(ticker: str = "", page: int = 1, limit: int = 10) -> list[ReportLink]:
    """
    네이버 금융 리서치에서 종목별 리포트 링크를 수집한다.

    Args:
        ticker: 종목코드 (예: "005930"). 빈 문자열이면 전체 리포트.
        page: 페이지 번호 (1부터 시작).
        limit: 최대 수집 건수.

    Returns:
        ReportLink 리스트.
    """
    params = {"page": page}
    if ticker:
        params["stockCd"] = ticker

    try:
        response = requests.get(RESEARCH_URL, params=params, headers=HEADERS, timeout=10)
        response.raise_for_status()
    except requests.RequestException as e:
        raise RuntimeError(f"네이버 금융 요청 실패: {e}") from e

    soup = BeautifulSoup(response.text, "lxml")
    rows = soup.select("table.type_1 tr")

    # 현재 네이버 금융 컬럼 순서 (2025 기준):
    # td[0]=종목명(ticker), td[1]=제목, td[2]=증권사, td[3]=PDF링크, td[4]=날짜, td[5]=조회수
    links: list[ReportLink] = []
    for row in rows:
        if len(links) >= limit:
            break

        cells = row.select("td")
        if len(cells) < 5:
            continue

        # PDF URL: td[3]의 앵커
        pdf_anchor = cells[3].select_one("a[href]")
        if not pdf_anchor:
            continue

        raw_href = pdf_anchor.get("href", "")
        pdf_url = _resolve_pdf_url(raw_href)
        if not pdf_url or not pdf_url.endswith(".pdf"):
            continue

        # ticker: td[0]의 앵커 href에서 code=XXXXXX 추출
        company_anchor = cells[0].select_one("a[href]")
        company_href = company_anchor.get("href", "") if company_anchor else ""
        extracted_ticker = _extract_ticker_from_url(company_href) or ticker

        # 제목: td[1], 증권사(analyst): td[2], 날짜: td[4]
        links.append(
            ReportLink(
                title=cells[1].get_text(strip=True),
                ticker=extracted_ticker,
                company_name=cells[0].get_text(strip=True),
                date=cells[4].get_text(strip=True) if len(cells) > 4 else "",
                analyst=cells[2].get_text(strip=True) if len(cells) > 2 else "",
                pdf_url=pdf_url,
            )
        )
        time.sleep(REQUEST_DELAY)

    return links


def fetch_multiple_pages(ticker: str = "", total_limit: int = 50) -> list[ReportLink]:
    """여러 페이지에 걸쳐 리포트 링크를 수집한다."""
    all_links: list[ReportLink] = []
    page = 1

    while len(all_links) < total_limit:
        remaining = total_limit - len(all_links)
        batch = fetch_report_links(ticker=ticker, page=page, limit=remaining)
        if not batch:
            break
        all_links.extend(batch)
        page += 1

    return all_links[:total_limit]


def _resolve_pdf_url(href: str) -> str:
    """상대 경로를 절대 URL로 변환한다."""
    if not href:
        return ""
    if href.startswith("http"):
        return href
    if href.startswith("//"):
        return f"https:{href}"
    return f"{BASE_URL}{href}"


def _extract_ticker_from_url(url: str) -> str:
    """URL에서 종목코드를 추출한다.
    네이버 금융은 종목 페이지 href에 'code=XXXXXX' 형식을 사용한다.
    """
    match = re.search(r"[?&]code=(\d{6})", url)
    return match.group(1) if match else ""
