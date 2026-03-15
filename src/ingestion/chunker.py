"""
섹션 헤더 기반 청킹 모듈.
금융 리포트의 섹션 구조("투자의견", "목표주가" 등)를 보존하면서 청크를 생성한다.
각 청크에는 출처 메타데이터가 포함된다.
"""

from dataclasses import asdict, dataclass

from .extractor import PageContent
from .metadata import ReportMetadata, detect_section

MIN_CHUNK_CHARS = 100   # 너무 짧은 청크는 병합 대상
MAX_CHUNK_CHARS = 2000  # 초과 시 단락 단위로 분할


@dataclass
class Chunk:
    content: str
    metadata: dict

    def to_dict(self) -> dict:
        return {
            "content": self.content,
            "metadata": self.metadata,
        }


def chunk_pages(pages: list[PageContent], report_metadata: ReportMetadata) -> list[Chunk]:
    """
    페이지 목록을 섹션 기반으로 청킹한다.

    Args:
        pages: PDF에서 추출한 PageContent 리스트.
        report_metadata: 리포트 메타데이터.

    Returns:
        Chunk 리스트.
    """
    raw_chunks = _split_into_sections(pages)
    merged = _merge_short_chunks(raw_chunks)
    final: list[Chunk] = []

    for section_name, page_num, text in merged:
        sub_chunks = _split_long_text(text, MAX_CHUNK_CHARS)
        for sub in sub_chunks:
            if not sub.strip():
                continue
            final.append(
                Chunk(
                    content=sub.strip(),
                    metadata={
                        "source": report_metadata.source,
                        "ticker": report_metadata.ticker,
                        "company_name": report_metadata.company_name,
                        "date": report_metadata.date,
                        "analyst": report_metadata.analyst,
                        "section": section_name,
                        "page": page_num,
                    },
                )
            )

    return final


def _split_into_sections(
    pages: list[PageContent],
) -> list[tuple[str, int, str]]:
    """
    페이지 텍스트를 섹션 헤더 기준으로 분할한다.

    Returns:
        (section_name, page_num, text) 튜플 리스트.
    """
    sections: list[tuple[str, int, str]] = []
    current_section = "서론"
    current_page = 1
    current_lines: list[str] = []

    for page in pages:
        plain = page.to_plain_text()
        lines = plain.splitlines()

        for line in lines:
            detected = detect_section(line)
            if detected:
                if current_lines:
                    sections.append(
                        (current_section, current_page, "\n".join(current_lines))
                    )
                current_section = detected
                current_page = page.page_num
                current_lines = [line]
            else:
                current_lines.append(line)

    if current_lines:
        sections.append((current_section, current_page, "\n".join(current_lines)))

    return sections


def _merge_short_chunks(
    chunks: list[tuple[str, int, str]],
) -> list[tuple[str, int, str]]:
    """
    MIN_CHUNK_CHARS 미만의 짧은 청크를 이전 청크와 병합한다.
    섹션 헤더가 다르면 병합하지 않는다.
    """
    if not chunks:
        return []

    merged: list[tuple[str, int, str]] = [chunks[0]]

    for section, page, text in chunks[1:]:
        prev_section, prev_page, prev_text = merged[-1]
        if len(text) < MIN_CHUNK_CHARS and section == prev_section:
            merged[-1] = (prev_section, prev_page, prev_text + "\n" + text)
        else:
            merged.append((section, page, text))

    return merged


def _split_long_text(text: str, max_chars: int) -> list[str]:
    """
    MAX_CHUNK_CHARS 초과 텍스트를 단락(\n\n) 기준으로 분할한다.
    단락이 여전히 길면 문장(.) 기준으로 재분할한다.
    """
    if len(text) <= max_chars:
        return [text]

    paragraphs = text.split("\n\n")
    result: list[str] = []
    buffer = ""

    for para in paragraphs:
        if len(buffer) + len(para) + 2 <= max_chars:
            buffer = (buffer + "\n\n" + para).strip()
        else:
            if buffer:
                result.append(buffer)
            # 단일 단락이 max_chars 초과면 문장 단위로 분할
            if len(para) > max_chars:
                result.extend(_split_by_sentence(para, max_chars))
                buffer = ""
            else:
                buffer = para

    if buffer:
        result.append(buffer)

    return result


def _split_by_sentence(text: str, max_chars: int) -> list[str]:
    """문장(. 또는 。) 기준으로 텍스트를 분할한다."""
    import re
    sentences = re.split(r"(?<=[.。])\s+", text)
    result: list[str] = []
    buffer = ""

    for sent in sentences:
        if len(buffer) + len(sent) + 1 <= max_chars:
            buffer = (buffer + " " + sent).strip()
        else:
            if buffer:
                result.append(buffer)
            buffer = sent

    if buffer:
        result.append(buffer)

    return result
