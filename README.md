# 📈 Investment Report RAG

증권사 리서치 리포트 기반 **LLM 개인 맞춤형 투자 분석 챗봇**

> RAG(Retrieval-Augmented Generation) + 투자 성향 페르소나 + Hallucination 방지

---

## 🎯 핵심 기능

| 기능 | 설명 |
|---|---|
| **PDF 자동 수집** | 네이버 금융 리서치센터 크롤링 |
| **Hybrid Search** | BM25 + Semantic(Vector) + RRF 결합 |
| **투자 성향 맞춤** | 공격형 / 중립형 / 안정형 페르소나 |
| **출처 인용** | `[출처: 파일명, p.N]` 자동 병기 |
| **Hallucination 방지** | 컨텍스트 외 수치 생성 차단 |
| **면책고지 자동 삽입** | 금융 컴플라이언스 준수 |
| **RAGAS 평가** | faithfulness / citation rate 등 정량 측정 |

---

## 🏗️ 아키텍처

```
[네이버 금융 크롤링]
        ↓
[PDF 추출] pdfplumber + PyMuPDF
        ↓
[섹션 기반 청킹] + 메타데이터(ticker, date, analyst, page)
        ↓
[OpenAI Embedding] text-embedding-3-small (dim=1536)
        ↓
[Qdrant 벡터 DB] + [BM25 인덱스]
        ↓
[Hybrid Search] BM25 + Semantic → RRF Fusion → Cross-Encoder Reranker
        ↓
[페르소나 프롬프트] + GPT-4o (temperature=0.2)
        ↓
[출처 명시 + 면책고지 답변] → Streamlit UI
```

---

## 🛠️ 기술 스택

| 분류 | 기술 |
|---|---|
| **LLM** | GPT-4o (OpenAI) |
| **임베딩** | text-embedding-3-small |
| **벡터 DB** | Qdrant (로컬) |
| **키워드 검색** | BM25 (rank-bm25) |
| **Reranker** | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| **PDF 추출** | pdfplumber + PyMuPDF |
| **크롤링** | requests + BeautifulSoup4 |
| **UI** | Streamlit |
| **평가** | RAGAS (faithfulness, context_precision 등) |

---

## 🚀 빠른 시작

### 1. 설치

```bash
git clone https://github.com/teriyakki-jin/investment-report-rag.git
cd investment-report-rag
pip install -r requirements.txt
```

### 2. 환경변수 설정

```bash
cp .env.example .env
# .env 파일에 OPENAI_API_KEY 입력
```

### 3. 데이터 수집 및 인덱싱

```bash
# 삼성전자 리포트 10개 수집
python src/pipeline.py --ticker 005930 --limit 10

# 벡터 인덱싱
python src/indexer.py
```

### 4. 앱 실행

```bash
streamlit run src/app.py
```

→ http://localhost:8501 접속

---

## 📁 프로젝트 구조

```
investment-report-rag/
├── src/
│   ├── crawler/
│   │   ├── naver_crawler.py   # 네이버 금융 크롤러
│   │   └── downloader.py      # PDF 다운로더 (중복 방지)
│   ├── ingestion/
│   │   ├── extractor.py       # pdfplumber + PyMuPDF 추출
│   │   ├── chunker.py         # 섹션 기반 청킹
│   │   └── metadata.py        # 메타데이터 파싱
│   ├── retrieval/
│   │   ├── embedder.py        # OpenAI 임베딩
│   │   ├── vector_store.py    # Qdrant CRUD
│   │   ├── bm25_index.py      # BM25 인덱스
│   │   └── hybrid_search.py   # RRF + Reranker
│   ├── generation/
│   │   ├── prompts.py         # 페르소나별 프롬프트
│   │   ├── generator.py       # GPT-4o 호출
│   │   └── rag_chain.py       # 검색→생성 통합
│   ├── evaluation/
│   │   ├── metrics.py         # RAGAS + 금융 커스텀 지표
│   │   ├── dataset.py         # Golden Q&A 데이터셋
│   │   └── runner.py          # 평가 실행기
│   ├── pipeline.py            # Phase 1 CLI
│   ├── indexer.py             # Phase 2 CLI
│   └── app.py                 # Streamlit UI
├── tests/
│   ├── test_generator.py
│   └── test_evaluation.py
├── requirements.txt
└── README.md
```

---

## 📊 평가 지표

| 지표 | 임계값 | 설명 |
|---|---|---|
| `faithfulness` | ≥ 0.85 | Hallucination 방지 (최중요) |
| `answer_relevancy` | ≥ 0.80 | 질문-답변 관련성 |
| `context_precision` | ≥ 0.75 | 검색 노이즈 비율 |
| `source_citation_rate` | ≥ 0.90 | 출처 인용 비율 |
| `disclaimer_presence` | = 1.00 | 면책고지 100% 필수 |

```bash
# 평가 실행
python src/evaluation/runner.py
```

---

## 💡 금융 도메인 특화 설계

- **섹션 헤더 청킹**: "투자의견", "목표주가", "리스크 요인" 단위로 분할 → 문맥 보존
- **날짜 감쇠**: 최신 리포트 우선 검색
- **종목코드 필터**: Qdrant 메타데이터 필터로 종목별 검색
- **낮은 Temperature(0.2)**: 사실 중심 답변 강제
- **면책고지 강제 삽입**: 금융 컴플라이언스 자동 준수

---

## ⚠️ 면책고지

본 프로젝트는 학습 및 포트폴리오 목적으로 제작되었습니다.
생성된 분석 결과는 정보 제공 목적이며, 투자 권유가 아닙니다.
투자 결정은 본인 판단과 책임 하에 이루어져야 합니다.
