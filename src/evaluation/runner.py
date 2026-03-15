"""
RAGAS 평가 실행기.

사용 예:
    python src/evaluation/runner.py
    python src/evaluation/runner.py --output data/eval_result.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from evaluation.dataset import build_dataset, load_dataset_from_file
from evaluation.metrics import (
    THRESHOLDS,
    CustomMetricResult,
    check_thresholds,
    evaluate_custom_metrics,
)

DEFAULT_OUTPUT = Path(__file__).parent.parent.parent / "data" / "eval_result.json"


def run_ragas(use_saved: bool = False) -> dict[str, float]:
    """
    RAGAS 기본 4개 지표를 평가하고 점수 딕셔너리를 반환한다.

    Args:
        use_saved: True면 저장된 JSON 데이터셋 사용.

    Returns:
        {"faithfulness": 0.xx, "answer_relevancy": 0.xx, ...}
    """
    dataset = load_dataset_from_file() if use_saved else build_dataset()

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=llm,
        embeddings=embeddings,
    )

    return result.to_pandas().mean(numeric_only=True).to_dict()


def run_custom(use_saved: bool = False) -> CustomMetricResult:
    """
    금융 특화 커스텀 지표를 계산한다.

    Returns:
        CustomMetricResult (source_citation_rate, numeric_accuracy_rate, disclaimer_presence).
    """
    dataset = load_dataset_from_file() if use_saved else build_dataset()
    df = dataset.to_pandas()

    return evaluate_custom_metrics(
        answers=df["answer"].tolist(),
        contexts_list=df["contexts"].tolist(),
    )


def print_report(ragas_scores: dict[str, float], custom: CustomMetricResult) -> None:
    """터미널에 평가 리포트를 출력한다."""
    all_scores = {
        **ragas_scores,
        "source_citation_rate": custom.source_citation_rate,
        "numeric_accuracy_rate": custom.numeric_accuracy_rate,
        "disclaimer_presence": custom.disclaimer_presence,
    }
    threshold_results = check_thresholds(all_scores)

    print("\n" + "=" * 55)
    print("  📊 RAG 평가 리포트 (금융 도메인)")
    print("=" * 55)
    print(f"  {'지표':<28} {'점수':>6}  {'임계값':>6}  {'결과'}")
    print("-" * 55)

    for metric, score in all_scores.items():
        threshold = THRESHOLDS.get(metric, "-")
        passed = threshold_results.get(metric, True)
        status = "✅ PASS" if passed else "❌ FAIL"
        threshold_str = f"{threshold:.2f}" if isinstance(threshold, float) else str(threshold)
        print(f"  {metric:<28} {score:>6.3f}  {threshold_str:>6}  {status}")

    print("=" * 55)
    fail_count = sum(1 for v in threshold_results.values() if not v)
    if fail_count == 0:
        print("  🎉 모든 지표 통과! 파이프라인 품질 양호.")
    else:
        print(f"  ⚠️  {fail_count}개 지표 임계값 미달. 파이프라인 개선 필요.")
    print("=" * 55 + "\n")


def save_result(
    ragas_scores: dict[str, float],
    custom: CustomMetricResult,
    output_path: Path = DEFAULT_OUTPUT,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ragas": ragas_scores,
        "custom": {
            "source_citation_rate": custom.source_citation_rate,
            "numeric_accuracy_rate": custom.numeric_accuracy_rate,
            "disclaimer_presence": custom.disclaimer_presence,
        },
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"결과 저장 완료: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 파이프라인 RAGAS 평가")
    parser.add_argument(
        "--saved", action="store_true",
        help="저장된 eval_dataset.json 사용 (기본: 시드 데이터)",
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT,
        help="결과 JSON 저장 경로",
    )
    parser.add_argument(
        "--no-save", action="store_true",
        help="결과를 파일에 저장하지 않음",
    )
    args = parser.parse_args()

    print("RAGAS 평가 실행 중...")
    ragas_scores = run_ragas(use_saved=args.saved)

    print("커스텀 지표 계산 중...")
    custom = run_custom(use_saved=args.saved)

    print_report(ragas_scores, custom)

    if not args.no_save:
        save_result(ragas_scores, custom, args.output)


if __name__ == "__main__":
    main()
