"""
PDF 텍스트/표 추출 모듈.
- pdfplumber: 표(Table) 추출에 특화
- PyMuPDF (fitz): 텍스트 블록 추출 및 좌표 기반 레이아웃 분석
두 결과를 페이지 단위로 병합해 반환한다.
"""

from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF
import pdfplumber


@dataclass
class PageContent:
    page_num: int
    text: str
    tables: list[list[list[str]]] = field(default_factory=list)

    def to_plain_text(self) -> str:
        """표를 TSV 형식 텍스트로 변환해 본문과 합친다."""
        parts = [self.text]
        for table in self.tables:
            rows = ["\t".join(cell or "" for cell in row) for row in table if row]
            parts.append("\n".join(rows))
        return "\n\n".join(filter(None, parts))


def extract_pdf(file_path: Path) -> list[PageContent]:
    """
    PDF 파일에서 페이지별 텍스트와 표를 추출한다.

    Args:
        file_path: PDF 파일 경로.

    Returns:
        PageContent 리스트 (페이지 순서대로).

    Raises:
        FileNotFoundError: 파일이 없는 경우.
        RuntimeError: 추출 중 오류 발생 시.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"PDF 파일을 찾을 수 없습니다: {file_path}")

    try:
        texts = _extract_text_pymupdf(file_path)
        tables_by_page = _extract_tables_pdfplumber(file_path)

        pages: list[PageContent] = []
        for page_num, text in enumerate(texts, start=1):
            tables = tables_by_page.get(page_num, [])
            pages.append(PageContent(page_num=page_num, text=text, tables=tables))

        return pages
    except Exception as e:
        raise RuntimeError(f"PDF 추출 실패 ({file_path.name}): {e}") from e


def _extract_text_pymupdf(file_path: Path) -> list[str]:
    """PyMuPDF로 페이지별 텍스트를 추출한다."""
    texts: list[str] = []
    with fitz.open(str(file_path)) as doc:
        for page in doc:
            blocks = page.get_text("blocks")
            # blocks: (x0, y0, x1, y1, text, block_no, block_type)
            # y0 기준 정렬로 읽기 순서 보장
            sorted_blocks = sorted(blocks, key=lambda b: (b[1], b[0]))
            page_text = "\n".join(
                b[4].strip() for b in sorted_blocks if b[6] == 0 and b[4].strip()
            )
            texts.append(page_text)
    return texts


def _extract_tables_pdfplumber(file_path: Path) -> dict[int, list[list[list[str]]]]:
    """pdfplumber로 페이지별 표를 추출한다."""
    tables_by_page: dict[int, list[list[list[str]]]] = {}

    with pdfplumber.open(str(file_path)) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            try:
                page_tables = page.extract_tables()
                if page_tables:
                    tables_by_page[i] = [
                        [[cell or "" for cell in row] for row in table]
                        for table in page_tables
                        if table
                    ]
            except Exception:
                # 특정 페이지 표 추출 실패는 무시하고 계속
                pass

    return tables_by_page
