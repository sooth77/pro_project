"""LangGraph로 만든 RAG 흐름.

    1. 질문 바꾸기   rewrite   EXAONE이 질문을 노트에 나올 법한 검색어로 바꾼다
    2. 검색          retrieve  원래 질문 + 바꾼 검색어로 각각 찾고, 합친 뒤 리랭커로 다시 줄 세운다
    3. 조각 확인     grade     찾은 조각 중 질문에 실제로 맞는 것만 남긴다
    4. 다시 검색     (분기)    맞는 조각이 없으면 1번으로 돌아간다(최대 MAX_ROUNDS번 검색)
    5. 답하기        generate  맞는 조각만 보고 출처 번호를 붙여 답한다
    6. 근거 확인     check     답이 조각에 근거했는지 본다. 아니면 5번을 한 번 더(최대 MAX_ANSWERS번)

실행 (EXAONE 서버가 localhost:8000에 열려 있어야 한다. 서버 준비는 rag/SERVING.md)
    .venv/bin/python -m rag.graph "KV 캐시가 왜 메모리를 많이 써?"
    .venv/bin/python -m rag.graph --show-docs "질문"

코드에서
    from rag.graph import RAG
    rag = RAG()
    result = rag.ask("질문")       # result["answer"], result["citations"], result["grounded"] ...
"""
import argparse
import os
import re
import threading
import time
from typing import TypedDict

os.environ.setdefault("HF_HUB_OFFLINE", "1")          # 검색 모델은 이미 받아 둔 것만 쓴다(폐쇄망)

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from rag import prompts, tracing
from rag.llm import text_of
from rag.retrieval import section_keys

MAX_ROUNDS = 2        # 검색은 최대 2번(처음 + 다시 검색 1번)
MAX_ANSWERS = 2       # 답하기는 최대 2번(처음 + 다시 쓰기 1번)
N_REWRITES = 2        # 한 번에 만드는 검색어 수
TOP_K = 5             # 모델에게 넘기는 조각 수
FETCH_K = 30          # 검색어 하나당 1차 후보 수
DOC_CHARS = 1200      # 지시문에 넣을 때 조각 하나의 최대 글자 수


class State(TypedDict, total=False):
    question: str
    queries: list         # 지금까지 써 본 검색어(원래 질문 포함)
    rounds: int           # 검색 횟수
    docs: list            # 이번 검색 결과(상위 TOP_K)
    relevant: list        # 그중 질문에 맞는다고 확인된 조각
    answer: str
    answers: int          # 답하기 횟수
    grounded: bool        # 답이 조각에 근거했는가
    check_reason: str


def docs_text(docs):
    parts = []
    for i, d in enumerate(docs, 1):
        where = " > ".join(x for x in (d["title"], d["heading"]) if x)
        parts.append(f"[{i}] {where}\n{d['text'][:DOC_CHARS]}")
    return "\n\n".join(parts)


def parse_lines(text, n):
    out = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"').strip()
        if line and line not in out:
            out.append(line)
    return out[:n]


def parse_numbers(text, n):
    nums = [int(x) for x in re.findall(r"\d+", text)]
    return sorted({k for k in nums if 1 <= k <= n})


class RAG:
    def __init__(self, retriever=None, llm=None):
        if retriever is None:
            from rag.retrieval import Retriever
            retriever = Retriever()
        if llm is None:
            from rag.llm import make_llm
            llm = make_llm()
        self.retriever, self.llm = retriever, llm
        self.search_lock = threading.Lock()     # 검색 모델은 한 번에 한 질문씩(여러 질문을 동시에 돌릴 때)
        self.graph = self.build()

    # ------------------------------------------------------------ 모델 호출
    def chat(self, system, user):
        return text_of(self.llm.invoke([SystemMessage(system), HumanMessage(user)]))

    # ------------------------------------------------------------ 단계
    def rewrite(self, s: State):
        question, tried = s["question"], s.get("queries") or []
        retry = s.get("rounds", 0) > 0
        raw = self.chat(prompts.REWRITE_SYSTEM, prompts.rewrite_user(question, tried, N_REWRITES, retry))
        new = [q for q in parse_lines(raw, N_REWRITES) if q not in tried]
        queries = (tried or [question]) + new          # 원래 질문은 항상 함께 검색한다
        return {"queries": queries}

    def retrieve(self, s: State):
        with self.search_lock:
            return self._retrieve(s)

    def _retrieve(self, s: State):
        r = self.retriever
        rankings = []
        for q in s["queries"]:
            hits = r.search(q, mode="hybrid", rerank=False, top_k=FETCH_K, fetch_k=FETCH_K)
            rankings.append([(h["chunk_id"], h["score"]) for h in hits])
        fused = r.rrf(rankings)[:FETCH_K]
        ranked = r.rerank(s["question"], fused)        # 마지막 줄 세우기는 원래 질문 기준
        docs = []
        for cid, score in ranked[:TOP_K]:
            c = r.by_id[cid]
            docs.append({"chunk_id": cid, "score": round(score, 4), "title": c["title"],
                         "heading": c["heading"], "source_path": c["source_path"],
                         "sources": [x["source_path"] for x in c["sources"]],
                         "sections": section_keys(c), "text": c["text"]})
        return {"docs": docs, "rounds": s.get("rounds", 0) + 1}

    def grade(self, s: State):
        docs = s["docs"]
        if not docs:
            return {"relevant": []}
        raw = self.chat(prompts.GRADE_SYSTEM, prompts.grade_user(s["question"], docs_text(docs)))
        picked = parse_numbers(raw, len(docs))
        if not picked and "없음" not in raw:          # 형식을 못 알아들으면 막지 않고 전부 쓴다
            picked = list(range(1, len(docs) + 1))
        return {"relevant": [docs[i - 1] for i in picked]}

    def after_grade(self, s: State):
        if s["relevant"] or s["rounds"] >= MAX_ROUNDS:
            return "generate"
        return "rewrite"

    def generate(self, s: State):
        n = s.get("answers", 0) + 1
        if not s["relevant"]:
            return {"answer": prompts.NOT_FOUND, "answers": n, "grounded": True,
                    "check_reason": "맞는 조각이 없어 답하지 않음"}
        system = prompts.ANSWER_SYSTEM + (prompts.STRICT_RETRY if n > 1 else "")
        answer = self.chat(system, prompts.answer_user(s["question"], docs_text(s["relevant"])))
        return {"answer": answer, "answers": n}

    def after_generate(self, s: State):
        return END if not s["relevant"] else "check"

    def check(self, s: State):
        if s["answer"].strip() == prompts.NOT_FOUND:
            return {"grounded": True, "check_reason": "모른다고 답함"}
        raw = self.chat(prompts.CHECK_SYSTEM,
                        prompts.check_user(s["question"], docs_text(s["relevant"]), s["answer"]))
        lines = [x.strip() for x in raw.splitlines() if x.strip()]
        first = lines[0] if lines else ""
        grounded = first.startswith("예") or (first.lower().startswith("yes"))
        return {"grounded": grounded, "check_reason": " ".join(lines[1:2]) or first}

    def after_check(self, s: State):
        if s["grounded"] or s["answers"] >= MAX_ANSWERS:
            return END
        return "generate"

    # ------------------------------------------------------------ 흐름
    def build(self):
        g = StateGraph(State)
        for name in ("rewrite", "retrieve", "grade", "generate", "check"):
            g.add_node(name, getattr(self, name))
        g.add_edge(START, "rewrite")
        g.add_edge("rewrite", "retrieve")
        g.add_edge("retrieve", "grade")
        g.add_conditional_edges("grade", self.after_grade, ["rewrite", "generate"])
        g.add_conditional_edges("generate", self.after_generate, ["check", END])
        g.add_conditional_edges("check", self.after_check, ["generate", END])
        return g.compile()

    def ask(self, question, tags=None, session_id=None):
        config = {"run_name": "rag", "recursion_limit": 25,
                  "metadata": {"prompt_version": prompts.PROMPT_VERSION}}
        cb = tracing.handler()
        if cb is not None:
            config["callbacks"] = [cb]
            config["metadata"]["langfuse_tags"] = tags or []
            if session_id:
                config["metadata"]["langfuse_session_id"] = session_id
        t = time.perf_counter()
        out = self.graph.invoke({"question": question}, config=config)
        out["seconds"] = round(time.perf_counter() - t, 2)
        out["citations"] = [
            {"n": int(k), **{f: out["relevant"][int(k) - 1][f] for f in ("title", "heading", "source_path")}}
            for k in sorted(set(re.findall(r"\[(\d+)\]", out.get("answer", ""))), key=int)
            if 1 <= int(k) <= len(out.get("relevant", []))
        ]
        return out


def main():
    p = argparse.ArgumentParser(description="자습 노트 RAG (LangGraph)")
    p.add_argument("question")
    p.add_argument("--show-docs", action="store_true", help="찾은 조각도 보여 준다")
    a = p.parse_args()
    rag = RAG()
    try:
        out = rag.ask(a.question)
    finally:
        tracing.flush()
        rag.retriever.close()
    print(out["answer"])
    print()
    for c in out["citations"]:
        print(f"[{c['n']}] {c['title']} > {c['heading']}  ({c['source_path']})")
    print(f"\n검색어: {out['queries']}")
    print(f"검색 {out['rounds']}번, 답하기 {out['answers']}번, 근거 확인: "
          f"{'통과' if out.get('grounded') else '실패'} ({out.get('check_reason', '')}), {out['seconds']}초")
    if a.show_docs:
        for i, d in enumerate(out["docs"], 1):
            mark = "맞음" if d in out["relevant"] else "안 맞음"
            print(f"\n--- [{i}] {mark} {d['title']} > {d['heading']} ({d['score']})\n{d['text'][:300]}")


if __name__ == "__main__":
    main()
