"""답을 만들어지는 대로 내보내기 (FastAPI 없이도 쓸 수 있는 부분).

LangGraph 흐름을 뒤에서 돌리면서 세 가지 사건을 차례로 내보낸다.
    step    단계 하나가 끝남 (first, route, rewrite, retrieve, grade, generate, check ...)
    token   답하기 단계에서 나온 글자 조각. 첫 token이 나온 시각이 첫 글자 시간(TTFT)이다
    restart 답을 다시 쓰기 시작함(기존 흐름에서 근거 확인에 실패한 경우). 화면의 답을 지운다
    done    마지막 결과: 답, 출처, 갈림길, 걸린 시간
"""
import queue
import re
import threading
import time

from langchain_core.callbacks import BaseCallbackHandler

from rag import prompts, tracing
from rag.llm import text_of

THOUGHT_START, THOUGHT_END = "<thought>", "</thought>"


class _Tokens(BaseCallbackHandler):
    """답하기(generate) 단계의 글자 조각만 골라 큐에 넣는다."""

    def __init__(self, out, t0):
        self.out, self.t0, self.nodes, self.generate_runs = out, t0, {}, 0

    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        node = (metadata or {}).get("langgraph_node")
        self.nodes[run_id] = node
        if node == "generate":
            self.generate_runs += 1
            if self.generate_runs > 1:
                self.out.put({"type": "restart", "t": self._t()})

    def on_llm_new_token(self, token, *, run_id, **kwargs):
        if token and self.nodes.get(run_id) == "generate":
            self.out.put({"type": "token", "text": token, "t": self._t()})

    def _t(self):
        return round(time.perf_counter() - self.t0, 3)


def citations(state):
    relevant = state.get("relevant") or []
    return [{"n": int(k), **{f: relevant[int(k) - 1][f] for f in ("title", "heading", "source_path")}}
            for k in sorted(set(re.findall(r"\[(\d+)\]", state.get("answer", ""))), key=int)
            if 1 <= int(k) <= len(relevant)]


def _brief_docs(docs):
    return [{"title": d["title"], "heading": d["heading"], "source_path": d["source_path"],
             "score": d.get("score")} for d in docs or []]


def stream_events(rag, question, tags=None, session_id=None):
    """사건(dict)을 차례로 내놓는 생성기. 흐름은 다른 스레드에서 돈다."""
    t0 = time.perf_counter()
    out = queue.Queue()
    config = {"run_name": "rag", "recursion_limit": 25, "callbacks": [_Tokens(out, t0)],
              "metadata": {"prompt_version": getattr(rag, "prompt_version", prompts.PROMPT_VERSION)}}
    lf = tracing.handler()                      # 폐쇄망(직접 모드): Langfuse가 같은 망에 있으면 바로 기록
    if lf is not None:
        config["callbacks"].append(lf)
        config["metadata"]["langfuse_tags"] = ["api", getattr(rag, "flow", "base"), *(tags or [])]
        if session_id:
            config["metadata"]["langfuse_session_id"] = session_id
    state = {"question": question}

    def work():
        try:
            for update in rag.graph.stream({"question": question}, config=config, stream_mode="updates"):
                for node, delta in (update or {}).items():
                    state.update(delta or {})
                    out.put({"type": "step", "node": node, "t": round(time.perf_counter() - t0, 3)})
        except Exception as e:                  # 서버가 꺼져 있는 등: 화면에 이유를 보여 준다
            out.put({"type": "error", "message": f"{type(e).__name__}: {e}"})
        finally:
            out.put(None)

    threading.Thread(target=work, daemon=True).start()
    ttft, said, thinking = None, "", False
    while (ev := out.get()) is not None:
        if ev["type"] == "restart":
            said, thinking = "", False
        if ev["type"] == "token":
            said += ev["text"]
            if said.lstrip().startswith(THOUGHT_START) and THOUGHT_END not in said:
                thinking = True                         # EXAONE 추론 모드의 생각 부분은 보내지 않는다
                continue
            if thinking:
                thinking = False
                ev = {**ev, "text": said.split(THOUGHT_END, 1)[1].lstrip()}
            if ttft is None:
                ttft = ev["t"]
        if ev["type"] == "error":
            yield ev
            return
        yield ev
    tracing.flush()
    answer = text_of(state.get("answer", "")) if state.get("answer") else ""
    state["answer"] = answer
    seconds = round(time.perf_counter() - t0, 2)
    yield {"type": "done", "answer": answer, "citations": citations(state),
           "ttft": ttft if ttft is not None else seconds, "seconds": seconds,
           "route": state.get("route", getattr(rag, "flow", "base")), "top_score": state.get("top_score"),
           "queries": state.get("queries", []), "rounds": state.get("rounds"),
           "grounded": state.get("grounded"), "check_reason": state.get("check_reason", ""),
           "docs": _brief_docs(state.get("docs")), "relevant": _brief_docs(state.get("relevant")),
           "not_found": answer.strip() == prompts.NOT_FOUND}
