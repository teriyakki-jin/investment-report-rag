"""
Streamlit RAG 리포트 챗봇 UI.

실행:
    cd D:/develop/rag-report
    streamlit run src/app.py
"""

import sys
from pathlib import Path

import streamlit as st

# src/ 를 sys.path에 추가 (상대 import 지원)
sys.path.insert(0, str(Path(__file__).parent))

from generation.prompts import Persona
from generation.rag_chain import build_chain, run, stream

# ── 페이지 설정 ──────────────────────────────────────────────
st.set_page_config(
    page_title="AI 투자 리포트",
    page_icon="📈",
    layout="wide",
)

st.title("📈 AI 맞춤형 투자 리포트")
st.caption("증권사 리서치 리포트 기반 RAG 답변 시스템")

# ── 세션 초기화 ──────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

if "chain" not in st.session_state:
    with st.spinner("인덱스 로딩 중..."):
        try:
            qdrant_client, bm25_index = build_chain()
            st.session_state.chain = (qdrant_client, bm25_index)
            st.session_state.chain_error = None
        except FileNotFoundError as e:
            st.session_state.chain = None
            st.session_state.chain_error = str(e)

# ── 사이드바: 검색 옵션 ──────────────────────────────────────
with st.sidebar:
    st.header("검색 옵션")

    persona_label = st.selectbox(
        "투자 성향",
        options=["중립형", "공격형", "안정형"],
        index=0,
    )
    persona_map = {
        "공격형": Persona.AGGRESSIVE,
        "중립형": Persona.NEUTRAL,
        "안정형": Persona.CONSERVATIVE,
    }
    persona = persona_map[persona_label]

    ticker = st.text_input("종목코드 필터 (선택)", placeholder="예: 005930")
    date_from = st.text_input("날짜 시작 (선택)", placeholder="예: 2024-01-01")
    date_to = st.text_input("날짜 끝 (선택)", placeholder="예: 2024-12-31")
    k = st.slider("참조 청크 수", min_value=3, max_value=10, value=5)
    use_reranker = st.toggle("Reranker 사용 (느림·정확)", value=False)

    st.divider()
    if st.button("대화 초기화"):
        st.session_state.messages = []
        st.rerun()

    st.caption("⚠️ 본 시스템은 정보 제공 목적이며 투자 권유가 아닙니다.")

# ── 인덱스 오류 표시 ─────────────────────────────────────────
if st.session_state.get("chain_error"):
    st.error(
        f"인덱스 로드 실패: {st.session_state.chain_error}\n\n"
        "먼저 `python src/pipeline.py` → `python src/indexer.py`를 실행하세요."
    )
    st.stop()

# ── 이전 대화 렌더링 ─────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📄 참고 출처"):
                for src in msg["sources"]:
                    st.text(src)

# ── 사용자 입력 ──────────────────────────────────────────────
if prompt := st.chat_input("종목이나 투자 관련 질문을 입력하세요..."):
    # 사용자 메시지 추가
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 어시스턴트 응답 스트리밍
    with st.chat_message("assistant"):
        qdrant_client, bm25_index = st.session_state.chain

        # 검색 + 출처 추출
        from generation.rag_chain import _to_dicts
        from retrieval.hybrid_search import hybrid_search
        from generation.generator import extract_sources

        with st.spinner("리포트 검색 중..."):
            hybrid_results = hybrid_search(
                query=prompt,
                qdrant_client=qdrant_client,
                bm25_index=bm25_index,
                k=k,
                ticker=ticker.strip(),
                date_from=date_from.strip(),
                date_to=date_to.strip(),
                use_reranker=use_reranker,
            )
            search_dicts = _to_dicts(hybrid_results)
            sources = extract_sources(search_dicts)

        # 스트리밍 답변
        from generation.generator import stream_answer
        response_text = st.write_stream(
            stream_answer(query=prompt, search_results=search_dicts, persona=persona)
        )

        # 출처 표시
        if sources:
            with st.expander("📄 참고 출처"):
                for src in sources:
                    st.text(src)

    # 대화 기록 저장
    st.session_state.messages.append({
        "role": "assistant",
        "content": response_text,
        "sources": sources,
    })
