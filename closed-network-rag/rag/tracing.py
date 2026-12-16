"""Langfuse 추적 연결. LangSmith는 쓰지 않는다(폐쇄망에서는 외부로 나갈 수 없으므로).

환경 변수 세 개가 모두 있을 때만 추적을 켠다. 없으면 추적 없이 그대로 돈다.
    LANGFUSE_PUBLIC_KEY   Langfuse 화면 > Settings > API Keys 에서 만든 공개 키
    LANGFUSE_SECRET_KEY   같은 곳의 비밀 키
    LANGFUSE_BASE_URL     직접 설치한 Langfuse 주소(예: http://localhost:3000)
"""
import os

# LangChain이 LangSmith로 추적을 보내지 않도록 확실히 끈다.
for key in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING"):
    os.environ[key] = "false"

REQUIRED = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")


def enabled():
    has_url = os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST")
    return bool(has_url) and all(os.environ.get(k) for k in REQUIRED)


def handler():
    """LangGraph 실행에 넘길 Langfuse 콜백. 추적이 꺼져 있으면 None."""
    if not enabled():
        return None
    from langfuse.langchain import CallbackHandler
    return CallbackHandler()


def flush():
    """프로그램이 끝나기 전에 남은 기록을 Langfuse로 보낸다."""
    if enabled():
        from langfuse import get_client
        get_client().flush()
