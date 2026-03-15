"""
RAGAS 평가용 Golden Q&A 데이터셋 빌더.

Golden dataset 구조:
  - question     : 사용자 질문
  - answer       : 정답 (사람이 직접 작성한 ground truth)
  - contexts     : 해당 질문 답변에 사용된 청크들
  - ground_truth : 핵심 사실 (contexts와 별도로 answer와 비교)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from datasets import Dataset

DATASET_PATH = Path(__file__).parent.parent.parent / "data" / "eval_dataset.json"


@dataclass
class GoldenSample:
    question: str
    answer: str          # ground truth answer
    contexts: list[str]  # 관련 청크 텍스트 리스트
    ground_truth: str    # 핵심 사실 요약 (RAGAS context_recall용)


# ── 시드 데이터 (수동 작성 샘플) ────────────────────────────
SEED_SAMPLES: list[GoldenSample] = [
    GoldenSample(
        question="삼성전자 목표주가가 얼마인가요?",
        answer=(
            "NH투자증권 리포트 기준 삼성전자(005930) 목표주가는 10만원이며, "
            "현재가 대비 약 25% 상승 여력이 있습니다. [출처: NH_005930_20240315.pdf, p.2] "
            "\n\n---\n⚠️ 본 내용은 정보 제공 목적이며, 투자 권유가 아닙니다."
        ),
        contexts=[
            "삼성전자 투자의견 BUY, 목표주가 100,000원 (상승 여력 25%). "
            "HBM3E 공급 확대 및 파운드리 수주 모멘텀 기대.",
            "2024년 영업이익 전망치 32조원, 전년 대비 +180% YoY.",
        ],
        ground_truth="삼성전자 목표주가는 10만원이며 상승 여력은 25%다.",
    ),
    GoldenSample(
        question="SK하이닉스의 HBM 관련 리스크 요인은 무엇인가요?",
        answer=(
            "SK하이닉스 HBM 관련 주요 리스크는 ① NVIDIA 의존도 과다 (매출의 40% 이상), "
            "② 삼성전자·마이크론의 HBM4 추격, ③ AI 서버 투자 사이클 둔화 가능성입니다. "
            "[출처: KB_000660_20240401.pdf, p.5] "
            "\n\n---\n⚠️ 본 내용은 정보 제공 목적이며, 투자 권유가 아닙니다."
        ),
        contexts=[
            "SK하이닉스 HBM 매출 의존도: NVIDIA향 40% 이상. 단일 고객 집중 리스크 존재.",
            "삼성전자 HBM4 2025년 양산 목표, 마이크론 HBM3E 공급 확대로 경쟁 심화 예상.",
            "AI 서버 CAPEX: 2024년 +60% YoY 성장 후 2025년 증가율 둔화 가능성.",
        ],
        ground_truth=(
            "SK하이닉스 HBM 리스크는 NVIDIA 의존도, 경쟁사 추격, "
            "AI 투자 사이클 둔화다."
        ),
    ),
    GoldenSample(
        question="LG에너지솔루션 배당수익률은 얼마인가요?",
        answer=(
            "LG에너지솔루션은 현재 무배당 정책을 유지하고 있으며, "
            "리포트에 배당수익률이 명시되지 않았습니다. "
            "[출처: Mirae_373220_20240201.pdf, p.8] "
            "\n\n---\n⚠️ 본 내용은 정보 제공 목적이며, 투자 권유가 아닙니다."
        ),
        contexts=[
            "LG에너지솔루션 배당: 해당 없음 (무배당). 설비투자(CAPEX) 우선 정책.",
        ],
        ground_truth="LG에너지솔루션은 무배당이며 배당수익률 정보가 없다.",
    ),
]


def build_dataset(samples: list[GoldenSample] | None = None) -> Dataset:
    """
    GoldenSample 리스트를 RAGAS Dataset으로 변환한다.

    Args:
        samples: 없으면 SEED_SAMPLES 사용.

    Returns:
        HuggingFace Dataset (question, answer, contexts, ground_truth 컬럼).
    """
    samples = samples or SEED_SAMPLES
    rows = {
        "question": [s.question for s in samples],
        "answer": [s.answer for s in samples],
        "contexts": [s.contexts for s in samples],
        "ground_truth": [s.ground_truth for s in samples],
    }
    return Dataset.from_dict(rows)


def save_dataset(samples: list[GoldenSample] | None = None) -> Path:
    """데이터셋을 JSON으로 저장하고 경로를 반환한다."""
    samples = samples or SEED_SAMPLES
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DATASET_PATH, "w", encoding="utf-8") as f:
        json.dump([asdict(s) for s in samples], f, ensure_ascii=False, indent=2)
    return DATASET_PATH


def load_dataset_from_file() -> Dataset:
    """저장된 JSON에서 RAGAS Dataset을 로드한다."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"데이터셋 파일이 없습니다: {DATASET_PATH}\n"
            "먼저 `save_dataset()`을 호출하세요."
        )
    with open(DATASET_PATH, encoding="utf-8") as f:
        rows_raw: list[dict] = json.load(f)

    rows = {
        "question": [r["question"] for r in rows_raw],
        "answer": [r["answer"] for r in rows_raw],
        "contexts": [r["contexts"] for r in rows_raw],
        "ground_truth": [r["ground_truth"] for r in rows_raw],
    }
    return Dataset.from_dict(rows)
