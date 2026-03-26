# Investment Report RAG

> 증권사 리서치 리포트 기반 LLM 투자 분석 시스템

---

## 개요

네이버 금융 리서치센터의 PDF 리포트를 자동 수집·처리해 **하이브리드 RAG(Retrieval-Augmented Generation)** 파이프라인을 구성합니다. 투자 성향(페르소나)에 따라 맞춤형 분석을 제공하며, NEXUS 주식 거래 플랫폼과 FastAPI로 연동됩니다.

---

## 기술 스택

| 분류 | 기술 |
|------|------|
| LLM | GPT-4o (OpenAI) |
| 임베딩 | text-embedding-3-small |
| 벡터 DB | Qdrant (로컬) |
| 키워드 검색 | BM25 (rank-bm25) |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| PDF 추출 | pdfplumber + PyMuPDF |
| 크롤링 | requests + BeautifulSoup4 |
| API 서버 | FastAPI + Uvicorn (port 8090) |
| 챗봇 UI | Streamlit (port 8501) |
| 평가 | RAGAS |

---

## 아키텍처

```
[네이버 금융 크롤링]
        ↓
[PDF 추출]  pdfplumber(표) + PyMuPDF(텍스트)
        ↓
[섹션 청킹]  투자의견 / 목표주가 / 실적전망 / 리스크 단위
        ↓  + 메타데이터 (ticker, date, analyst, page)
[Qdrant 벡터 DB]  +  [BM25 인덱스]
        ↓
[Hybrid Search]  BM25 + Semantic → RRF Fusion → Cross-Encoder Reranker
        ↓
[페르소나 프롬프트]  공격형 / 중립형 / 안정형
        ↓
[GPT-4o]  temperature=0.2, 출처 인용 강제
        ↓
[답변 + 출처 + 면책고지]
    ├── FastAPI  →  NEXUS 프론트엔드 (/ai-report)
    └── Streamlit  →  단독 챗봇 UI
```

---

## 주요 기능

| 기능 | 설명 |
|------|------|
| PDF 자동 수집 | 네이버 금융 리서치센터 크롤링 |
| 하이브리드 검색 | BM25 + Semantic + RRF 결합 |
| 투자 성향 맞춤 | 공격형 / 중립형 / 안정형 페르소나 |
| 출처 인용 | `[출처: 파일명, p.N]` 자동 병기 |
| Hallucination 방지 | 컨텍스트 외 수치 생성 차단 |
| 면책고지 자동 삽입 | 금융 컴플라이언스 준수 |
| FastAPI 서버 | NEXUS 플랫폼과 HTTP 연동 |

---

## 빠른 시작

### 1. 설치

```bash
git clone https://github.com/teriyakki-jin/investment-report-rag.git
cd investment-report-rag
pip install -r requirements.txt
```

### 2. 환경 변수

```bash
cp .env.example .env
# .env 파일에 OPENAI_API_KEY 입력
```

### 3. 데이터 수집 및 인덱싱

```bash
# 종목별 리포트 수집 (PDF → processed/*.json)
python src/pipeline.py --ticker 005930 --limit 10
python src/pipeline.py --ticker 000660 --limit 10

# Qdrant + BM25 인덱싱
python src/indexer.py
```

### 4. 실행

```bash
# FastAPI 서버 (NEXUS 연동용)
uvicorn src.api_server:app --port 8090 --reload

# Streamlit 챗봇 UI (단독 사용)
streamlit run src/app.py
```

---

## API 서버 (FastAPI)

`http://localhost:8090`

| Method | Endpoint | 설명 |
|--------|----------|------|
| POST | `/query` | RAG 질의응답 |
| GET | `/reports` | 인덱싱된 리포트 목록 |
| GET | `/health` | 서버 상태 확인 |

### POST /query 요청 예시

```json
{
  "query": "삼성전자 목표주가와 투자의견은?",
  "ticker": "005930",
  "persona": "neutral",
  "k": 5,
  "date_from": "2024-01-01",
  "date_to": "2024-12-31"
}
```

`persona`: `neutral` | `aggressive` | `conservative`

---

## 프로젝트 구조

```
rag-report/
├── src/
│   ├── crawler/
│   │   ├── naver_crawler.py   # 네이버 금융 크롤러
│   │   └── downloader.py      # PDF 다운로더 (중복 방지)
│   ├── ingestion/
│   │   ├── extractor.py       # pdfplumber + PyMuPDF 추출
│   │   ├── chunker.py         # 섹션 기반 청킹
│   │   └── metadata.py        # 메타데이터 파싱 (regex)
│   ├── retrieval/
│   │   ├── embedder.py        # OpenAI 임베딩
│   │   ├── vector_store.py    # Qdrant CRUD
│   │   ├── bm25_index.py      # BM25 인덱스
│   │   └── hybrid_search.py   # RRF + Reranker
│   ├── generation/
│   │   ├── prompts.py         # 페르소나별 프롬프트
│   │   ├── generator.py       # GPT-4o 호출
│   │   └── rag_chain.py       # 검색→생성 통합 체인
│   ├── evaluation/
│   │   ├── metrics.py         # RAGAS + 금융 커스텀 지표
│   │   └── runner.py          # 평가 실행기
│   ├── api_server.py          # FastAPI 서버 (port 8090)
│   ├── pipeline.py            # 수집 → 추출 → 청킹 CLI
│   ├── indexer.py             # Qdrant + BM25 인덱싱 CLI
│   └── app.py                 # Streamlit 챗봇 UI
├── data/
│   ├── raw/                   # 원본 PDF
│   └── processed/             # 청킹된 JSON
├── tests/
├── requirements.txt
└── .env.example
```

---

## 평가 지표 (RAGAS)

| 지표 | 목표값 | 설명 |
|------|--------|------|
| `faithfulness` | ≥ 0.85 | Hallucination 방지 |
| `answer_relevancy` | ≥ 0.80 | 질문-답변 관련성 |
| `context_precision` | ≥ 0.75 | 검색 노이즈 비율 |
| `source_citation_rate` | ≥ 0.90 | 출처 인용 비율 |
| `disclaimer_presence` | = 1.00 | 면책고지 100% 필수 |

```bash
python src/evaluation/runner.py
```

---

## 면책고지

본 프로젝트는 학습 및 포트폴리오 목적으로 제작되었습니다.
생성된 분석 결과는 정보 제공 목적이며, 투자 권유가 아닙니다.
투자 결정은 본인 판단과 책임 하에 이루어져야 합니다.
