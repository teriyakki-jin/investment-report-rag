"""
RAG 리포트 FastAPI 서버
stock-api 백엔드 또는 프론트엔드에서 HTTP로 호출 가능

실행:
    cd D:/develop/rag-report
    uvicorn src.api_server:app --port 8090 --reload

엔드포인트:
    POST /query         - RAG 질의응답
    GET  /reports       - 인덱싱된 종목 리포트 목록
    GET  /health        - 헬스체크
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import json

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

from generation.prompts import Persona
from generation.rag_chain import RAGResponse, build_chain, run
from retrieval.vector_store import get_client

app = FastAPI(
    title="RAG 리포트 API",
    description="증권사 리서치 리포트 기반 RAG 답변 시스템",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── 체인 초기화 ─────────────────────────────────────────────────
try:
    _qdrant, _bm25 = build_chain()
    _chain_ready = True
except Exception as e:
    _chain_ready = False
    _qdrant = _bm25 = None
    logger.warning("RAG 체인 초기화 실패: %s — /query 불가", e)


# ── 요청/응답 모델 ────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str = Field(..., description="질문 (예: '삼성전자 목표주가는?')")
    ticker: Optional[str] = Field("", description="종목코드 필터 (예: '005930')")
    persona: Optional[str] = Field("neutral", description="답변 스타일: neutral|aggressive|conservative")
    k: Optional[int] = Field(5, ge=1, le=20, description="검색할 청크 수")
    date_from: Optional[str] = Field("", description="시작일 필터 (yyyy-MM-dd)")
    date_to: Optional[str] = Field("", description="종료일 필터 (yyyy-MM-dd)")


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    chunk_count: int
    ticker: Optional[str]


class ReportInfo(BaseModel):
    ticker: str
    filename: str
    date: Optional[str]
    analyst: Optional[str]


# ── 엔드포인트 ────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status": "ok",
        "chain_ready": _chain_ready,
    }


@app.get("/reports", response_model=list[ReportInfo])
def list_reports():
    """processed 디렉토리의 인덱싱된 리포트 목록"""
    processed_dir = Path(__file__).parent.parent / "data" / "processed"
    reports = []
    for f in sorted(processed_dir.glob("*.json")):
        try:
            chunks = json.loads(f.read_text(encoding="utf-8"))
            meta = chunks[0].get("metadata", {}) if chunks else {}
            reports.append(ReportInfo(
                ticker=meta.get("ticker", f.stem.split("_")[0]),
                filename=f.name,
                date=meta.get("date"),
                analyst=meta.get("analyst"),
            ))
        except Exception:
            pass
    return reports


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if not _chain_ready:
        raise HTTPException(503, detail="RAG 체인이 초기화되지 않았습니다. Qdrant와 인덱스를 확인하세요.")

    persona_map = {
        "neutral":      Persona.NEUTRAL,
        "aggressive":   Persona.AGGRESSIVE,
        "conservative": Persona.CONSERVATIVE,
    }
    persona = persona_map.get(req.persona or "neutral", Persona.NEUTRAL)

    try:
        result: RAGResponse = run(
            query=req.query,
            qdrant_client=_qdrant,
            bm25_index=_bm25,
            persona=persona,
            k=req.k or 5,
            ticker=req.ticker or "",
            date_from=req.date_from or "",
            date_to=req.date_to or "",
        )
        return QueryResponse(
            answer=result.answer,
            sources=result.sources,
            chunk_count=len(result.retrieved_chunks),
            ticker=req.ticker,
        )
    except Exception as e:
        raise HTTPException(500, detail=f"RAG 처리 실패: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api_server:app", host="0.0.0.0", port=8090, reload=True)
