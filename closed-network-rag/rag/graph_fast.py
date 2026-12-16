"""빠른 LangGraph 흐름: 질문 그대로 먼저 찾고, 필요할 때만 EXAONE을 더 부른다.

기존 흐름(rag/graph.py)은 답의 첫 글자가 나오기 전에 EXAONE을 두 번(질문 바꾸기, 조각 확인) 부른다.
지난 평가에서 질문 바꾸기는 검색을 눈에 띄게 좋게 하지 못했다(노트 MRR 차이 95% 구간에 0이 들어감).
그래서 이 흐름은 대부분의 질문을 바로 답하기로 보내고, 어려운 질문만 긴 길로 보낸다.

    1. 먼저 검색  first      질문 그대로 하이브리드 + 리랭커 (LLM 없음)
    2. 갈림길     route      LLM 없이 판단
         direct   리랭커 1위 점수가 높음                         → 5
         multi    여러 개념을 잇는 표현 + 상위 조각이 여러 노트에 흩어짐 → 3
                  (EXAONE이 개념이 하나라고 하면 multi_one으로 기록하고 1번 결과로 답한다)
         rewrite  1위 점수가 낮음                                → 4
    3. 개념 나누기  decompose → 개념별 검색 retrieve_multi → 5
       (EXAONE이 개념이 하나뿐이라고 하면 1번 결과로 바로 5)
    4. 질문 바꾸기  rewrite → retrieve → grade (기존 흐름과 같음, 최대 2번 검색) → 5
    5. 답하기     generate   스트리밍. 첫 글자 시간은 여기서 정해진다
    6. 근거 확인   check      결과만 표시하고 답을 다시 쓰지는 않는다(화면의 답이 바뀌지 않게)

기준값은 환경 변수로 바꿀 수 있다. 평가 결과(갈림길과 1위 점수 기록)를 보고 정한다.
    RAG_FAST_HIGH   0.5   이 점수 이상이면 바로 답하기
    RAG_FAST_KEEP   0.05  바로 답하기에서 이 점수 미만의 조각은 넘기지 않는다(최소 1개는 넘김)

    python -m rag.graph_fast "KV 캐시가 왜 메모리를 많이 써?"
"""
import argparse
import os
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from rag import prompts, tracing
from rag.graph import MAX_ROUNDS, RAG, TOP_K, State, parse_lines

FAST_VERSION = prompts.PROMPT_VERSION + "+fast.1"
HIGH = float(os.environ.get("RAG_FAST_HIGH", "0.5"))
KEEP = float(os.environ.get("RAG_FAST_KEEP", "0.05"))
PER_CONCEPT = 3          # 개념 하나당 가져오는 조각 수
MAX_CONCEPTS = 3

# 여러 개념을 잇는 질문에 자주 나오는 표현
LINK_RE = re.compile(
    r"관계|연결|이어지|이어져|이어 줘|영향|함께|같이|비교|차이|달라|다른 점|같고|각각|[Vv][Ss]\.?\s|더해서|어떻게 쓰여|방법과|하고,|이고,|[가-힣]고,|,\s.*(어떻게|뭐|언제|왜|무슨)|할 때.*(하려면|어떻게 묶|무슨 일)|면,.*(어떻게 돼|어떻게 해)|는지는")

DECOMPOSE_SYSTEM = "너는 질문을 검색 단위로 나누는 도우미다. " + prompts.NOTE_STYLE
MULTI_HINT = ("\n5. 이 질문은 여러 개념을 잇는다. 개념마다 자료의 근거를 들어 설명하고, "
              "마지막에 개념 사이의 관계를 한두 문장으로 정리한다.")


def decompose_user(question, n):
    return (
        f"질문: {question}\n\n"
        f"이 질문이 서로 다른 개념 여러 개를 함께 묻는다면, 개념마다 노트에서 찾을 검색어를 최대 {n}개 써라.\n"
        "- 한 줄에 검색어 하나만 쓰고, 번호나 설명은 쓰지 마라.\n"
        "- 노트에 나올 법한 전문 용어로 써라.\n"
        "- 개념이 하나뿐인 질문이면 '하나'라고만 써라."
    )


class FastState(State, total=False):
    route: str            # direct | multi | rewrite
    first: list           # 1번 검색 결과
    top_score: float      # 리랭커 1위 점수
    notes_in_top: int     # 상위 조각이 걸친 노트 수
    subqueries: list


class FastRAG(RAG):
    flow = "fast"

    # ------------------------------------------------------------ 1. 먼저 검색
    def first(self, s: FastState):
        with self.search_lock:
            hits = self.retriever.search(s["question"], mode="hybrid", rerank=True, top_k=TOP_K)
        for h in hits:
            h["score"] = round(float(h["score"]), 4)
        top = hits[0]["score"] if hits else 0.0
        notes = len({h["source_path"] for h in hits})
        return {"first": hits, "docs": hits, "top_score": top, "notes_in_top": notes,
                "queries": [s["question"]], "rounds": 1}

    # ------------------------------------------------------------ 2. 갈림길 (LLM 없음)
    def route(self, s: FastState):
        if not s["first"]:
            return {"route": "rewrite"}
        if LINK_RE.search(s["question"]) and s["notes_in_top"] >= 2:
            return {"route": "multi"}
        if s["top_score"] >= HIGH:
            keep = [d for d in s["first"] if d["score"] >= KEEP] or s["first"][:1]
            return {"route": "direct", "relevant": keep}
        return {"route": "rewrite"}

    def after_route(self, s: FastState):
        return {"direct": "generate", "multi": "decompose", "rewrite": "rewrite"}[s["route"]]

    # ------------------------------------------------------------ 3. 개념 나누기
    def decompose(self, s: FastState):
        raw = self.chat(DECOMPOSE_SYSTEM, decompose_user(s["question"], MAX_CONCEPTS))
        subs = [] if raw.strip().startswith("하나") else parse_lines(raw, MAX_CONCEPTS)
        if len(subs) < 2:                              # 개념이 하나뿐 → 1번 결과로 바로 답하기
            keep = [d for d in s["first"] if d["score"] >= KEEP] or s["first"][:1]
            return {"route": "multi_one", "subqueries": [], "relevant": keep}
        return {"subqueries": subs, "queries": [s["question"]] + subs}

    def after_decompose(self, s: FastState):
        return "retrieve_multi" if s.get("subqueries") else "generate"

    def retrieve_multi(self, s: FastState):
        """개념마다 따로 찾고, 개념별로 번갈아 담는다(한 개념이 자리를 다 차지하지 않게)."""
        r = self.retriever
        with self.search_lock:
            per = [r.search(q, mode="hybrid", rerank=True, top_k=PER_CONCEPT) for q in s["subqueries"]]
        docs, seen = [], set()
        for i in range(PER_CONCEPT):
            for hits in per:
                if i < len(hits) and hits[i]["chunk_id"] not in seen and len(docs) < TOP_K:
                    seen.add(hits[i]["chunk_id"])
                    hits[i]["score"] = round(float(hits[i]["score"]), 4)
                    docs.append(hits[i])
        return {"docs": docs, "relevant": docs, "rounds": 1}

    # ------------------------------------------------------------ 5. 답하기
    def generate(self, s: FastState):
        n = s.get("answers", 0) + 1
        if not s.get("relevant"):
            return {"answer": prompts.NOT_FOUND, "answers": n, "grounded": True,
                    "check_reason": "맞는 조각이 없어 답하지 않음"}
        from rag.graph import docs_text
        system = prompts.ANSWER_SYSTEM + (MULTI_HINT if s.get("subqueries") else "")
        answer = self.chat(system, prompts.answer_user(s["question"], docs_text(s["relevant"])))
        return {"answer": answer, "answers": n}

    def after_check(self, s: FastState):
        return END                                       # 다시 쓰지 않는다

    # ------------------------------------------------------------ 흐름
    def build(self):
        g = StateGraph(FastState)
        for name in ("first", "route", "decompose", "retrieve_multi", "rewrite", "retrieve", "grade",
                     "generate", "check"):
            g.add_node(name, getattr(self, name))
        g.add_edge(START, "first")
        g.add_edge("first", "route")
        g.add_conditional_edges("route", self.after_route, ["generate", "decompose", "rewrite"])
        g.add_conditional_edges("decompose", self.after_decompose, ["retrieve_multi", "generate"])
        g.add_edge("retrieve_multi", "generate")
        g.add_edge("rewrite", "retrieve")
        g.add_edge("retrieve", "grade")
        g.add_conditional_edges("grade", self.after_grade, ["rewrite", "generate"])
        g.add_conditional_edges("generate", self.after_generate, ["check", END])
        g.add_edge("check", END)
        return g.compile()

    def ask(self, question, tags=None, session_id=None):
        return super().ask(question, tags=["fast", *(tags or [])], session_id=session_id)


def main():
    p = argparse.ArgumentParser(description="자습 노트 RAG (빠른 흐름)")
    p.add_argument("question")
    a = p.parse_args()
    rag = FastRAG()
    try:
        out = rag.ask(a.question)
    finally:
        tracing.flush()
        rag.retriever.close()
    print(out["answer"], "\n")
    for c in out["citations"]:
        print(f"[{c['n']}] {c['title']} > {c['heading']}  ({c['source_path']})")
    print(f"\n갈림길: {out['route']} (1위 점수 {out.get('top_score')}, 노트 {out.get('notes_in_top')}개)"
          f" · 검색어 {out['queries']} · {out['seconds']}초")


if __name__ == "__main__":
    main()
