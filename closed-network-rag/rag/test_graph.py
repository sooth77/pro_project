"""EXAONE 서버 없이 LangGraph 흐름만 확인하는 시험.

진짜 검색(bge-m3·BM25·리랭커)은 그대로 쓰고, 답하기 모델만 정해진 말을 돌려주는 가짜로 바꾼다.
    .venv/bin/python -m rag.test_graph
"""
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from rag import prompts
from rag.graph import MAX_ANSWERS, MAX_ROUNDS, RAG
from rag.retrieval import Retriever


REWRITES = ["1. KV cache 메모리 사용량\n2. PagedAttention 블록 단위 관리",
            "- KV Cache 크기 계산\n- 디코딩 단계 메모리 병목"]


def fake_llm(grade="1, 2", check="예\n자료에 나온다.", answer="KV 캐시는 앞 토큰의 값을 저장해요 [1]. 그래서 메모리를 써요 [2]."):
    calls = []

    def reply(messages):
        system = messages[0].content
        if system == prompts.REWRITE_SYSTEM:
            calls.append("rewrite")
            text = REWRITES[(calls.count("rewrite") - 1) % len(REWRITES)]
        elif system == prompts.GRADE_SYSTEM:
            calls.append("grade"); text = grade
        elif system.startswith(prompts.ANSWER_SYSTEM):
            calls.append("generate" + ("_strict" if prompts.STRICT_RETRY in system else "")); text = answer
        elif system == prompts.CHECK_SYSTEM:
            calls.append("check"); text = check
        else:
            raise AssertionError(system)
        return AIMessage(text)

    return RunnableLambda(reply), calls


def main():
    r = Retriever()
    q = "토큰을 만들 때마다 앞에서 계산한 걸 저장해 두는 방식이 메모리를 왜 많이 먹어?"

    llm, calls = fake_llm()
    out = RAG(r, llm).ask(q)
    assert calls == ["rewrite", "grade", "generate", "check"], calls
    assert out["queries"][0] == q and len(out["queries"]) == 3, out["queries"]
    assert out["rounds"] == 1 and out["answers"] == 1 and out["grounded"] is True
    assert len(out["docs"]) == 5 and len(out["relevant"]) == 2 and len(out["citations"]) == 2
    print(f"1. 기본 흐름 통과 ({out['seconds']}초)")
    for i, d in enumerate(out["docs"], 1):
        print(f"   [{i}] {d['title']} > {d['heading']}")

    llm, calls = fake_llm(grade="없음")
    out = RAG(r, llm).ask(q)
    assert calls == ["rewrite", "grade"] * MAX_ROUNDS, calls
    assert out["answer"] == prompts.NOT_FOUND and out["rounds"] == MAX_ROUNDS
    assert len(out["queries"]) == 5, out["queries"]       # 다시 검색할 때 검색어가 늘어난다
    print(f"   ({out['seconds']}초)")
    print("2. 맞는 조각이 없으면 다시 검색하고, 그래도 없으면 모른다고 답함: 통과")

    llm, calls = fake_llm(check="아니오\n자료에 없는 내용이 있다.")
    out = RAG(r, llm).ask(q)
    assert calls == ["rewrite", "grade", "generate", "check", "generate_strict", "check"], calls
    assert out["answers"] == MAX_ANSWERS and out["grounded"] is False
    print("3. 근거가 없으면 더 엄격하게 다시 쓰고, 그래도 실패면 실패로 표시: 통과")

    llm, calls = fake_llm(grade="잘 모르겠습니다")
    out = RAG(r, llm).ask(q)
    assert len(out["relevant"]) == 5
    print("4. 확인 단계가 형식에 안 맞게 답하면 막지 않고 조각을 모두 씀: 통과")
    r.close()


if __name__ == "__main__":
    main()
