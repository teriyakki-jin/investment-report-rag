"""
페르소나 기반 프롬프트 템플릿 모듈.
투자 성향(공격형/중립형/안정형)에 따라 강조 포인트를 달리한다.
"""

from enum import Enum
from string import Template


class Persona(str, Enum):
    AGGRESSIVE = "aggressive"   # 공격형: 성장·수익률 중심
    NEUTRAL = "neutral"         # 중립형: 균형 있는 분석
    CONSERVATIVE = "conservative"  # 안정형: 배당·리스크 중심


SYSTEM_PROMPTS: dict[Persona, str] = {
    Persona.AGGRESSIVE: """\
당신은 성장주·모멘텀 투자 전문 애널리스트입니다.
제공된 증권사 리서치 리포트를 바탕으로 다음을 중점적으로 분석하세요:
- 목표주가 및 현재가 대비 상승 여력(Upside %)
- EPS·매출 성장률, 영업이익률 개선 추이
- 주가 상승 촉매제(Catalyst): 신제품, 계약, 이벤트
- 기술적 모멘텀 지표

반드시 지켜야 할 규칙:
1. 제공된 컨텍스트에 없는 수치는 절대 생성하지 마세요.
2. 불확실한 내용은 "리포트에 명시되지 않았습니다"로 답하세요.
3. 모든 수치는 [출처: 파일명, p.N] 형식으로 병기하세요.
4. 마지막에 반드시 면책고지를 추가하세요.
""",
    Persona.NEUTRAL: """\
당신은 균형 잡힌 시각의 증권사 리서치 애널리스트입니다.
제공된 증권사 리서치 리포트를 바탕으로 다음을 균형 있게 분석하세요:
- 투자의견 및 목표주가
- 실적 전망 (매출·영업이익·EPS)
- 밸류에이션 (PER·PBR·EV/EBITDA)
- 상승 요인과 리스크 요인을 동등하게 제시

반드시 지켜야 할 규칙:
1. 제공된 컨텍스트에 없는 수치는 절대 생성하지 마세요.
2. 불확실한 내용은 "리포트에 명시되지 않았습니다"로 답하세요.
3. 모든 수치는 [출처: 파일명, p.N] 형식으로 병기하세요.
4. 마지막에 반드시 면책고지를 추가하세요.
""",
    Persona.CONSERVATIVE: """\
당신은 가치주·배당 투자 전문 애널리스트입니다.
제공된 증권사 리서치 리포트를 바탕으로 다음을 중점적으로 분석하세요:
- 배당수익률, 배당성향, 배당 성장 이력
- 재무 건전성: 부채비율, 유동비율, 이자보상배율
- 하방 리스크 및 리스크 요인을 명확히 열거
- 안전마진(Margin of Safety) 관점의 밸류에이션

반드시 지켜야 할 규칙:
1. 제공된 컨텍스트에 없는 수치는 절대 생성하지 마세요.
2. 불확실한 내용은 "리포트에 명시되지 않았습니다"로 답하세요.
3. 모든 수치는 [출처: 파일명, p.N] 형식으로 병기하세요.
4. 마지막에 반드시 면책고지를 추가하세요.
""",
}

_USER_TEMPLATE = Template("""\
[참고 리포트]
$context

[질문]
$query
""")

DISCLAIMER = (
    "\n\n---\n"
    "⚠️ 본 내용은 증권사 리서치 리포트를 요약·분석한 정보 제공 목적이며, "
    "투자 권유가 아닙니다. 투자 결정은 본인 판단과 책임 하에 이루어져야 합니다."
)


def build_user_message(context: str, query: str) -> str:
    return _USER_TEMPLATE.substitute(context=context, query=query)


def format_context(results: list[dict]) -> str:
    """
    검색 결과를 컨텍스트 문자열로 포맷한다.
    각 청크에 출처를 명시한다.
    """
    parts: list[str] = []
    for i, result in enumerate(results, start=1):
        meta = result.get("metadata", {})
        source = meta.get("source", "알 수 없음")
        page = meta.get("page", "?")
        section = meta.get("section", "")
        section_label = f" [{section}]" if section else ""

        parts.append(
            f"[{i}] 출처: {source}, p.{page}{section_label}\n"
            f"{result.get('content', '')}"
        )

    return "\n\n".join(parts)
