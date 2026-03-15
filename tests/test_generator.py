"""generation 모듈 단위 테스트."""

from unittest.mock import MagicMock, patch

import pytest

from src.generation.prompts import (
    DISCLAIMER,
    Persona,
    build_user_message,
    format_context,
)


# ── prompts ──────────────────────────────────────────────────

def test_format_context_includes_source():
    results = [
        {
            "content": "삼성전자 목표주가 10만원",
            "metadata": {"source": "NH_005930.pdf", "page": 3, "section": "투자의견"},
        }
    ]
    ctx = format_context(results)
    assert "NH_005930.pdf" in ctx
    assert "p.3" in ctx
    assert "투자의견" in ctx
    assert "삼성전자" in ctx


def test_format_context_multiple_results():
    results = [
        {"content": "내용1", "metadata": {"source": "a.pdf", "page": 1, "section": ""}},
        {"content": "내용2", "metadata": {"source": "b.pdf", "page": 2, "section": "밸류에이션"}},
    ]
    ctx = format_context(results)
    assert "[1]" in ctx
    assert "[2]" in ctx
    assert "밸류에이션" in ctx


def test_format_context_empty():
    assert format_context([]) == ""


def test_build_user_message_substitutes():
    msg = build_user_message(context="컨텍스트 내용", query="삼성전자 투자의견은?")
    assert "컨텍스트 내용" in msg
    assert "삼성전자 투자의견은?" in msg


def test_build_user_message_no_template_artifacts():
    msg = build_user_message(context="ctx", query="q")
    assert "$" not in msg


# ── generator (mock) ─────────────────────────────────────────

@patch("src.generation.generator.get_client")
def test_generate_answer_empty_results(mock_get_client):
    from src.generation.generator import generate_answer
    result = generate_answer("질문", [], Persona.NEUTRAL)
    assert "찾을 수 없습니다" in result
    mock_get_client.assert_not_called()


@patch("src.generation.generator.OpenAI")
@patch("src.generation.generator.os.getenv", return_value="sk-test-key")
def test_generate_answer_includes_disclaimer(mock_env, mock_openai_cls):
    mock_client = MagicMock()
    mock_openai_cls.return_value = mock_client

    mock_choice = MagicMock()
    mock_choice.message.content = "삼성전자 매수 의견입니다."
    mock_client.chat.completions.create.return_value = MagicMock(
        choices=[mock_choice]
    )

    from src.generation import generator
    # 클라이언트 캐시 초기화
    generator._client = None

    from src.generation.generator import generate_answer
    results = [{"content": "투자의견 매수", "metadata": {"source": "test.pdf", "page": 1, "section": ""}}]
    answer = generate_answer("삼성전자 투자의견?", results, Persona.NEUTRAL)

    assert DISCLAIMER in answer
    assert "삼성전자" in answer


@patch("src.generation.generator.OpenAI")
@patch("src.generation.generator.os.getenv", return_value="sk-test-key")
def test_generate_answer_calls_correct_model(mock_env, mock_openai_cls):
    mock_client = MagicMock()
    mock_openai_cls.return_value = mock_client

    mock_choice = MagicMock()
    mock_choice.message.content = "답변"
    mock_client.chat.completions.create.return_value = MagicMock(choices=[mock_choice])

    from src.generation import generator
    generator._client = None

    from src.generation.generator import GPT_MODEL, generate_answer
    results = [{"content": "텍스트", "metadata": {"source": "x.pdf", "page": 1, "section": ""}}]
    generate_answer("질문", results, Persona.AGGRESSIVE)

    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["model"] == GPT_MODEL
    assert call_kwargs["temperature"] == 0.2


def test_extract_sources_deduplicates():
    from src.generation.generator import extract_sources
    results = [
        {"content": "a", "metadata": {"source": "x.pdf", "page": 1}},
        {"content": "b", "metadata": {"source": "x.pdf", "page": 1}},
        {"content": "c", "metadata": {"source": "y.pdf", "page": 2}},
    ]
    sources = extract_sources(results)
    assert len(sources) == 2
    assert "x.pdf p.1" in sources
    assert "y.pdf p.2" in sources


# ── persona 프롬프트 차별화 검증 ─────────────────────────────

def test_persona_prompts_are_distinct():
    from src.generation.prompts import SYSTEM_PROMPTS
    prompts = list(SYSTEM_PROMPTS.values())
    assert len(set(prompts)) == 3  # 세 페르소나 모두 다른 프롬프트


def test_aggressive_prompt_mentions_upside():
    from src.generation.prompts import SYSTEM_PROMPTS
    assert "상승 여력" in SYSTEM_PROMPTS[Persona.AGGRESSIVE]


def test_conservative_prompt_mentions_dividend():
    from src.generation.prompts import SYSTEM_PROMPTS
    assert "배당" in SYSTEM_PROMPTS[Persona.CONSERVATIVE]
