"""RAG 채팅 앱 (Streamlit).

    cd ~/Downloads/study-rag-20261113
    .venv/bin/streamlit run rag/app.py

질문하면 LangGraph 흐름(질문 바꾸기 → 검색 → 조각 확인 → 답하기 → 근거 확인)으로 답한다.
- 검색(bge-m3 + BM25 + 리랭커)은 이 컴퓨터에서 돈다.
- 답하기(EXAONE)는 vLLM 서버에 접속한다. 주소는 RAG_LLM_BASE_URL(기본 http://localhost:8000/v1).
  서버가 꺼져 있으면 답 대신 찾은 노트 조각만 보여 준다.
"""
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import streamlit as st

st.set_page_config(page_title="RAG", page_icon="📚", layout="centered")


@st.cache_resource(show_spinner="검색 모델을 불러오는 중이에요 (처음 한 번, 20초쯤)...")
def get_retriever():
    from rag.retrieval import Retriever
    return Retriever()


@st.cache_resource
def get_rag():
    from rag.graph import RAG
    return RAG(retriever=get_retriever())


def llm_base():
    return os.environ.get("RAG_LLM_BASE_URL", "http://localhost:8000/v1")


def llm_ready():
    try:
        urllib.request.urlopen(llm_base().rstrip("/") + "/models", timeout=2)
        return True
    except Exception:
        return False


def show_docs(docs, relevant=None):
    for i, d in enumerate(docs, 1):
        mark = "" if relevant is None else (" ✅" if d in relevant else " ▫️")
        with st.expander(f"[{i}]{mark} {d['title']} › {d['heading']}"):
            st.caption(d["source_path"])
            st.markdown(d["text"])


def render(msg):
    """채팅 기록 한 칸을 그린다."""
    if msg["role"] == "user":
        st.markdown(msg["content"])
        return
    st.markdown(msg["content"])
    out = msg.get("out")
    if not out:
        return
    if out.get("citations"):
        st.markdown("**출처**")
        for c in out["citations"]:
            st.caption(f"[{c['n']}] {c['title']} › {c['heading']}  ·  {c['source_path']}")
    if "rounds" in out:
        st.caption(f"검색 {out['rounds']}번 · 답하기 {out['answers']}번 · 근거 확인 "
                   f"{'통과 ✅' if out.get('grounded') else '실패 ⚠️'} · {out['seconds']}초")
        with st.expander("진행 과정 보기"):
            st.markdown("**검색에 쓴 말**\n" + "\n".join(f"- {q}" for q in out["queries"]))
            if out.get("check_reason"):
                st.markdown(f"**근거 확인:** {out['check_reason']}")
            st.markdown("**찾은 조각** (✅ = 질문에 맞다고 판단해 답에 쓴 조각)")
            show_docs(out["docs"], out["relevant"])
    elif out.get("docs"):
        show_docs(out["docs"])


# ------------------------------------------------------------------ 옆 메뉴
ready = llm_ready()
with st.sidebar:
    st.header("📚 RAG")
    if ready:
        st.success("EXAONE 연결됨")
    else:
        st.warning("EXAONE 꺼짐 · 검색만 해요")
    st.caption(f"답하기 서버: {llm_base()}")
    st.divider()
    st.markdown("**흐름**\n\n질문 바꾸기 → 검색 → 조각 확인 → (다시 검색) → 답하기 → 근거 확인")
    st.markdown("**검색**\n\nbge-m3 + BM25 + 리랭커\n\n노트 70개 · 조각 2,254개")
    if st.button("대화 지우기", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ------------------------------------------------------------------ 채팅
st.title("📚 RAG")
st.caption("자습 노트에서 찾아 답해요. 답마다 어느 노트에서 왔는지 출처를 달아요.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        render(m)

if q := st.chat_input("질문을 입력하세요 (예: KV 캐시가 왜 메모리를 많이 써?)"):
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        if ready:
            with st.spinner("찾고 답을 쓰는 중이에요... (20초쯤)"):
                try:
                    out = get_rag().ask(q)
                    msg = {"role": "assistant", "content": out["answer"], "out": out}
                except Exception as e:
                    msg = {"role": "assistant", "content": f"답을 만들다 오류가 났어요: `{type(e).__name__}: {e}`"}
        else:
            with st.spinner("노트에서 찾는 중이에요..."):
                hits = get_retriever().search(q, mode="hybrid", rerank=True, top_k=5)
            msg = {"role": "assistant",
                   "content": "EXAONE 서버가 꺼져 있어서 답은 쓰지 못했어요. 대신 질문에 가장 맞는 노트 조각 5개를 찾았어요.",
                   "out": {"docs": hits}}
        render(msg)
    st.session_state.messages.append(msg)
