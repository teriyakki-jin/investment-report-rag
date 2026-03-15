"""evaluation 모듈 단위 테스트."""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from datasets import Dataset

from src.evaluation.dataset import (
    SEED_SAMPLES,
    GoldenSample,
    build_dataset,
    save_dataset,
)
from src.evaluation.metrics import (
    DISCLAIMER_KEYWORD,
    THRESHOLDS,
    CustomMetricResult,
    check_thresholds,
    evaluate_custom_metrics,
)


# ── dataset ──────────────────────────────────────────────────

def test_build_dataset_returns_hf_dataset():
    ds = build_dataset()
    assert isinstance(ds, Dataset)


def test_build_dataset_has_required_columns():
    ds = build_dataset()
    assert set(ds.column_names) >= {"question", "answer", "contexts", "ground_truth"}


def test_build_dataset_uses_seed_samples():
    ds = build_dataset()
    assert len(ds) == len(SEED_SAMPLES)


def test_build_dataset_custom_samples():
    samples = [
        GoldenSample(
            question="질문1",
            answer="답변1",
            contexts=["ctx1"],
            ground_truth="gt1",
        )
    ]
    ds = build_dataset(samples)
    assert len(ds) == 1
    assert ds["question"][0] == "질문1"


def test_save_dataset_creates_json():
    with tempfile.TemporaryDirectory() as tmpdir:
        with patch("src.evaluation.dataset.DATASET_PATH", Path(tmpdir) / "eval.json"):
            from src.evaluation import dataset as ds_module
            path = save_dataset()
            assert path.exists()

            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            assert isinstance(data, list)
            assert len(data) == len(SEED_SAMPLES)
            assert "question" in data[0]


# ── metrics: evaluate_custom_metrics ─────────────────────────

def _make_answer_with_citation() -> str:
    return (
        "삼성전자 목표주가 100,000원 [출처: NH_005930.pdf, p.2]"
        f"\n\n---\n⚠️ 본 내용은 정보 제공 목적이며, {DISCLAIMER_KEYWORD}"
    )


def _make_answer_no_citation() -> str:
    return f"삼성전자 목표주가 100,000원\n\n{DISCLAIMER_KEYWORD}"


def _make_answer_no_disclaimer() -> str:
    return "삼성전자 목표주가 100,000원 [출처: NH_005930.pdf, p.2]"


def test_citation_rate_high_when_citation_present():
    result = evaluate_custom_metrics(
        answers=[_make_answer_with_citation()],
        contexts_list=[["삼성전자 목표주가 100,000원"]],
    )
    assert result.source_citation_rate == 1.0


def test_citation_rate_zero_when_no_citation():
    result = evaluate_custom_metrics(
        answers=[_make_answer_no_citation()],
        contexts_list=[["삼성전자 목표주가 100,000원"]],
    )
    assert result.source_citation_rate == 0.0


def test_disclaimer_presence_full_when_included():
    result = evaluate_custom_metrics(
        answers=[_make_answer_with_citation()],
        contexts_list=[["컨텍스트"]],
    )
    assert result.disclaimer_presence == 1.0


def test_disclaimer_presence_zero_when_missing():
    result = evaluate_custom_metrics(
        answers=[_make_answer_no_disclaimer()],
        contexts_list=[["컨텍스트"]],
    )
    assert result.disclaimer_presence == 0.0


def test_numeric_accuracy_perfect_when_numbers_in_context():
    result = evaluate_custom_metrics(
        answers=["PER 12.3배 [출처: x.pdf, p.1]\n\n투자 권유가 아닙니다."],
        contexts_list=[["PER 12.3배 적용"]],
    )
    assert result.numeric_accuracy_rate == 1.0


def test_numeric_accuracy_zero_when_hallucinated():
    result = evaluate_custom_metrics(
        answers=["목표주가 999,999원 [출처: x.pdf, p.1]\n\n투자 권유가 아닙니다."],
        contexts_list=[["전혀 다른 내용"]],
    )
    assert result.numeric_accuracy_rate == 0.0


def test_evaluate_multiple_samples():
    answers = [_make_answer_with_citation(), _make_answer_no_citation()]
    contexts = [["ctx1"], ["ctx2"]]
    result = evaluate_custom_metrics(answers, contexts)
    assert isinstance(result, CustomMetricResult)
    assert result.source_citation_rate == 0.5   # 둘 중 하나만 인용


# ── check_thresholds ─────────────────────────────────────────

def test_check_thresholds_all_pass():
    scores = {k: v + 0.01 for k, v in THRESHOLDS.items()}
    results = check_thresholds(scores)
    assert all(results.values())


def test_check_thresholds_faithfulness_fail():
    scores = {**{k: 1.0 for k in THRESHOLDS}, "faithfulness": 0.50}
    results = check_thresholds(scores)
    assert results["faithfulness"] is False


def test_check_thresholds_disclaimer_must_be_1():
    scores = {**{k: 1.0 for k in THRESHOLDS}, "disclaimer_presence": 0.99}
    results = check_thresholds(scores)
    assert results["disclaimer_presence"] is False


def test_check_thresholds_ignores_missing_keys():
    results = check_thresholds({"faithfulness": 0.90})
    assert "faithfulness" in results
    assert "answer_relevancy" not in results


# ── threshold 값 검증 ────────────────────────────────────────

def test_faithfulness_threshold_is_strict():
    assert THRESHOLDS["faithfulness"] >= 0.85


def test_disclaimer_threshold_is_mandatory():
    assert THRESHOLDS["disclaimer_presence"] == 1.0
