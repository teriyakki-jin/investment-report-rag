"""
GPT-4o 기반 답변 생성 모듈.
스트리밍과 논스트리밍 모두 지원하며, Hallucination 방지 규칙을 강제한다.
"""

import os
from collections.abc import Generator
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from .prompts import DISCLAIMER, Persona, build_user_message, format_context

load_dotenv(Path(__file__).parent.parent.parent / ".env")

GPT_MODEL = "gpt-4o"
MAX_TOKENS = 2048
TEMPERATURE = 0.2   # 금융 답변은 낮은 temperature로 사실 중심 유지

_client: OpenAI | None = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY 환경변수가 설정되지 않았습니다.")
        _client = OpenAI(api_key=api_key)
    return _client


def generate_answer(
    query: str,
    search_results: list[dict],
    persona: Persona = Persona.NEUTRAL,
) -> str:
    """
    검색 결과를 컨텍스트로 GPT-4o 답변을 생성한다.

    Args:
        query: 사용자 질문.
        search_results: hybrid_search 결과 (content + metadata).
        persona: 투자 성향 페르소나.

    Returns:
        면책고지가 포함된 최종 답변 문자열.
    """
    from .prompts import SYSTEM_PROMPTS
    if not search_results:
        return "관련 리포트를 찾을 수 없습니다. 다른 키워드로 검색해 보세요."

    context = format_context(search_results)
    user_message = build_user_message(context=context, query=query)
    system_prompt = SYSTEM_PROMPTS[persona]

    client = get_client()
    response = client.chat.completions.create(
        model=GPT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
    )

    answer = response.choices[0].message.content or ""
    return answer + DISCLAIMER


def stream_answer(
    query: str,
    search_results: list[dict],
    persona: Persona = Persona.NEUTRAL,
) -> Generator[str, None, None]:
    """
    스트리밍으로 답변을 생성한다 (Streamlit용).

    Yields:
        답변 텍스트 조각.
    """
    from .prompts import SYSTEM_PROMPTS
    if not search_results:
        yield "관련 리포트를 찾을 수 없습니다. 다른 키워드로 검색해 보세요."
        return

    context = format_context(search_results)
    user_message = build_user_message(context=context, query=query)
    system_prompt = SYSTEM_PROMPTS[persona]

    client = get_client()
    stream = client.chat.completions.create(
        model=GPT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        stream=True,
    )

    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta

    yield DISCLAIMER


def extract_sources(search_results: list[dict]) -> list[str]:
    """답변에 사용된 출처 목록을 반환한다."""
    seen: set[str] = set()
    sources: list[str] = []
    for result in search_results:
        meta = result.get("metadata", {})
        source = meta.get("source", "")
        page = meta.get("page", "?")
        label = f"{source} p.{page}"
        if label not in seen:
            seen.add(label)
            sources.append(label)
    return sources
