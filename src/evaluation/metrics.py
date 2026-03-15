"""
금융 도메인 특화 RAGAS 지표 정의.

RAGAS 기본 지표:
  - faithfulness      : 답변이 컨텍스트에 충실한가 (Hallucination 방지, 금융 최중요)
  - answer_relevancy  : 질문과 답변의 관련성
  - context_precision : 검색된 청크가 실제로 유용한가 (노이즈 비율)
  - context_recall    : 필요한 정보를 빠뜨리지 않았는가

금융 커스텀 지표:
  - source_citation_rate   : 출처 인용 비율 (규정 준수)
  - numeric_accuracy_rate  : 수치 정확도 (목표주가/PER 등 hallucination 여부)
  - disclaimer_presence    : 면책고지 포함 여부
"""

from dataclasses import dataclass
import re

from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

# RAGAS 기본 평가 지표 묶음
BASE_METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]

# 금융에서 임계값 (이 아래면 재학습/파이프라인 개선 필요)
THRESHOLDS: dict[str, float] = {
    "faithfulness": 0.85,       # Hallucination 허용 최대 15%
    "answer_relevancy": 0.80,
    "context_precision": 0.75,
    "context_recall": 0.70,
    "source_citation_rate": 0.90,   # 출처 인용 90% 이상
    "disclaimer_presence": 1.00,    # 면책고지 100% 필수
}

CITATION_PATTERN = re.compile(r"\[출처:.+?p\.\d+\]")
NUMERIC_PATTERN = re.compile(r"\d[\d,]*\.?\d*\s*(?:원|만원|억|배|%|bp)")
DISCLAIMER_KEYWORD = "투자 권유가 아닙니다"


@dataclass
class CustomMetricResult:
    source_citation_rate: float     # 0.0 ~ 1.0
    numeric_accuracy_rate: float    # 0.0 ~ 1.0 (컨텍스트에 없는 수치 비율의 역수)
    disclaimer_presence: float      # 0.0 or 1.0


def evaluate_custom_metrics(
    answers: list[str],
    contexts_list: list[list[str]],
) -> CustomMetricResult:
    """
    RAGAS가 측정하지 못하는 금융 특화 지표를 직접 계산한다.

    Args:
        answers: 생성된 답변 리스트.
        contexts_list: 각 답변에 대응하는 청크 리스트.

    Returns:
        CustomMetricResult.
    """
    citation_scores: list[float] = []
    numeric_scores: list[float] = []
    disclaimer_scores: list[float] = []

    for answer, contexts in zip(answers, contexts_list):
        # 1. 출처 인용 비율
        citations = CITATION_PATTERN.findall(answer)
        citation_scores.append(1.0 if citations else 0.0)

        # 2. 수치 Hallucination 검사
        #    답변의 수치가 컨텍스트 어딘가에 등장하는지 확인
        answer_numbers = NUMERIC_PATTERN.findall(answer)
        if answer_numbers:
            context_blob = " ".join(contexts)
            matched = sum(1 for num in answer_numbers if num in context_blob)
            numeric_scores.append(matched / len(answer_numbers))
        else:
            numeric_scores.append(1.0)   # 수치 없으면 패스

        # 3. 면책고지 포함 여부
        disclaimer_scores.append(1.0 if DISCLAIMER_KEYWORD in answer else 0.0)

    return CustomMetricResult(
        source_citation_rate=_mean(citation_scores),
        numeric_accuracy_rate=_mean(numeric_scores),
        disclaimer_presence=_mean(disclaimer_scores),
    )


def check_thresholds(scores: dict[str, float]) -> dict[str, bool]:
    """
    각 지표가 임계값을 통과했는지 반환한다.
    True = PASS, False = FAIL
    """
    return {
        metric: scores.get(metric, 0.0) >= threshold
        for metric, threshold in THRESHOLDS.items()
        if metric in scores
    }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
