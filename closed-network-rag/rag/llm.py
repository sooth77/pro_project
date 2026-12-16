"""답하기 모델(EXAONE) 연결.

모델은 vLLM 서버에서 돌리고, 이 코드는 OpenAI 형식 주소로 접속만 한다.
SSH 터널을 쓰면 서버가 런팟·Colab·사내 GPU 서버 어디에 있어도 주소는 늘 localhost다.

환경 변수 (없으면 기본값)
    RAG_LLM_BASE_URL   http://localhost:8000/v1   vLLM 서버 주소(SSH 터널 끝)
    RAG_LLM_MODEL      exaone                     vLLM의 --served-model-name
    RAG_LLM_API_KEY    EMPTY                      vLLM에 --api-key를 걸었을 때만 필요
    RAG_LLM_MAX_TOKENS 1024                       답 최대 길이
    RAG_LLM_TIMEOUT    120                        요청 하나의 최대 대기 시간(초)
"""
import os
import re

THOUGHT_RE = re.compile(r"<thought>.*?</thought>", re.S)


def make_llm(**overrides):
    from langchain_openai import ChatOpenAI

    opts = dict(
        base_url=os.environ.get("RAG_LLM_BASE_URL", "http://localhost:8000/v1"),
        model=os.environ.get("RAG_LLM_MODEL", "exaone"),
        api_key=os.environ.get("RAG_LLM_API_KEY", "EMPTY"),
        max_tokens=int(os.environ.get("RAG_LLM_MAX_TOKENS", "1024")),
        timeout=float(os.environ.get("RAG_LLM_TIMEOUT", "120")),
        temperature=0,          # 같은 질문에는 같은 답: 평가와 비교를 위해
        max_retries=1,
    )
    opts.update(overrides)
    return ChatOpenAI(**opts)


def text_of(message):
    """모델 답에서 글자만 꺼낸다. EXAONE 4.0 추론 모드의 <thought> 부분은 버린다."""
    content = message.content if hasattr(message, "content") else str(message)
    if isinstance(content, list):
        content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return THOUGHT_RE.sub("", content).strip()
