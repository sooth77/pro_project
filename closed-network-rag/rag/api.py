"""자습 노트 RAG API (FastAPI) + 확인 화면.

    cd ~/Downloads/study-rag-20261113
    .venv/bin/uvicorn rag.api:app --host 127.0.0.1 --port 8001
    브라우저에서 http://127.0.0.1:8001        확인 화면 (연한 초록)
                 http://127.0.0.1:8001/docs   API 문서

주소
    GET  /health       검색기 준비, EXAONE 연결, 흐름 이름
    POST /search       검색만 (EXAONE 없이도 됨)        {"question": "...", "top_k": 5}
    POST /ask          답을 한 번에                      {"question": "..."}
    POST /ask/stream   답을 만들어지는 대로 (SSE)        {"question": "..."}

환경 변수
    RAG_FLOW           fast(기본) 또는 base. fast는 rag/graph_fast.py, base는 rag/graph.py
    RAG_LLM_BASE_URL   EXAONE(vLLM) 주소. rag/llm.py와 같다
    LANGFUSE_*         있으면 질문마다 Langfuse에 바로 기록한다(직접 모드). rag/tracing.py와 같다

서버는 127.0.0.1에만 연다. 인터넷에 열지 않는다(폐쇄망 원칙).
"""
import json
import os
import threading
import urllib.request
from contextlib import asynccontextmanager

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from rag.streaming import stream_events

FLOW = os.environ.get("RAG_FLOW", "fast")
_state = {"retriever": None, "rag": None}
_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app):
    from rag.retrieval import Retriever
    _state["retriever"] = Retriever()            # 검색 모델은 서버를 켤 때 한 번만 준비한다
    _state["retriever"].search("준비", mode="hybrid", rerank=True, top_k=1)   # 첫 질문이 느리지 않게 미리 한 번
    yield
    _state["retriever"].close()


app = FastAPI(title="자습 노트 RAG", version=FLOW, lifespan=lifespan)


def llm_base():
    return os.environ.get("RAG_LLM_BASE_URL", "http://localhost:8000/v1").rstrip("/")


def llm_ready():
    try:
        urllib.request.urlopen(llm_base() + "/models", timeout=2)
        return True
    except Exception:
        return False


def get_rag():
    with _lock:
        if _state["rag"] is None:
            from rag.llm import make_llm
            if FLOW == "fast":
                from rag.graph_fast import FAST_VERSION, FastRAG as cls
                version = FAST_VERSION
            else:
                from rag.graph import RAG as cls
                from rag.prompts import PROMPT_VERSION as version
            rag = cls(retriever=_state["retriever"], llm=make_llm(streaming=True, stream_usage=True))
            rag.flow, rag.prompt_version = FLOW, version
            _state["rag"] = rag
        return _state["rag"]


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=500, description="질문")
    session_id: str | None = Field(None, max_length=100, description="Langfuse에서 대화를 묶을 이름(선택)")


class SearchIn(AskIn):
    top_k: int = Field(5, ge=1, le=20)


@app.get("/health")
def health():
    return {"retriever": _state["retriever"] is not None, "llm": llm_ready(), "llm_base_url": llm_base(),
            "flow": FLOW}


@app.post("/search")
def search(body: SearchIn):
    r = _state["retriever"]
    with get_rag().search_lock:              # 답하기와 같은 자물쇠: 검색 모델은 한 번에 한 질문씩
        hits = r.search(body.question, mode="hybrid", rerank=True, top_k=body.top_k)
    return [{**{k: h[k] for k in ("title", "heading", "source_path")}, "score": round(float(h["score"]), 4),
             "text": h["text"][:600]} for h in hits]


def _need_llm():
    if not llm_ready():
        raise HTTPException(503, f"EXAONE 서버에 연결할 수 없어요: {llm_base()}. /search는 쓸 수 있어요.")


@app.post("/ask")
def ask(body: AskIn):
    _need_llm()
    final = None
    for ev in stream_events(get_rag(), body.question, tags=["ask"], session_id=body.session_id):
        if ev["type"] == "error":
            raise HTTPException(500, ev["message"])
        if ev["type"] == "done":
            final = ev
    return final


@app.post("/ask/stream")
def ask_stream(body: AskIn):
    _need_llm()

    def sse():
        for ev in stream_events(get_rag(), body.question, tags=["stream"], session_id=body.session_id):
            yield f"event: {ev['type']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/", response_class=HTMLResponse)
def page():
    return PAGE.replace("{{FLOW}}", FLOW)


# 확인 화면: Streamlit 앱(.streamlit/config.toml)과 같은 연한 초록 색
PAGE = """<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>RAG 확인</title>
<style>
  :root { --bg:#EAF6EC; --panel:#D6EEDB; --primary:#2E7D32; --text:#1F2A21; --muted:#4B5E4F; --line:#B9DDBF; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font:16px/1.6 -apple-system, "Apple SD Gothic Neo", "Noto Sans KR", sans-serif; }
  main { max-width:820px; margin:0 auto; padding:32px 20px 64px; }
  h1 { margin:0 0 4px; font-size:26px; }
  .sub { color:var(--muted); margin:0 0 20px; font-size:14px; }
  form { display:flex; gap:8px; }
  textarea { flex:1; min-height:52px; resize:vertical; padding:12px 14px; border:1px solid var(--line); border-radius:10px;
             background:#fff; color:var(--text); font:inherit; }
  textarea:focus { outline:2px solid var(--primary); border-color:transparent; }
  button { padding:0 20px; border:0; border-radius:10px; background:var(--primary); color:#fff; font:inherit; font-weight:600; cursor:pointer; }
  button:disabled { opacity:.5; cursor:default; }
  .status { display:flex; flex-wrap:wrap; gap:6px; margin:16px 0 8px; min-height:28px; }
  .chip { padding:2px 10px; border-radius:999px; background:var(--panel); font-size:13px; color:var(--muted); }
  .chip.on { background:var(--primary); color:#fff; }
  .metrics { display:grid; grid-template-columns:repeat(4, 1fr); gap:8px; margin:8px 0 16px; }
  .metric { background:var(--panel); border-radius:10px; padding:10px 12px; }
  .metric b { display:block; font-size:20px; font-variant-numeric:tabular-nums; }
  .metric span { font-size:12px; color:var(--muted); }
  #answer { background:#fff; border:1px solid var(--line); border-radius:12px; padding:16px 18px; min-height:80px; white-space:pre-wrap; }
  #answer:empty::before { content:"질문하면 여기에 답이 나와요."; color:var(--muted); }
  details { margin-top:14px; background:var(--panel); border-radius:10px; padding:8px 14px; }
  summary { cursor:pointer; font-weight:600; }
  ol, ul { margin:8px 0; padding-left:22px; }
  li { margin:2px 0; font-size:14px; }
  .src { color:var(--muted); font-size:12px; }
  .err { color:#B3261E; }
  @media (max-width:600px) { .metrics { grid-template-columns:repeat(2, 1fr); } form { flex-direction:column; } button { padding:10px; } }
</style></head>
<body><main>
  <h1>📚 RAG 확인</h1>
  <p class="sub">자습 노트에서 찾아 답해요 · 흐름 <b>{{FLOW}}</b> · 서버는 이 컴퓨터 안(127.0.0.1)에서만 열려요</p>
  <form id="f"><textarea id="q" placeholder="질문을 입력하세요 (예: KV 캐시가 왜 메모리를 많이 써?)"></textarea><button id="go">묻기</button></form>
  <div class="status" id="steps"></div>
  <div class="metrics">
    <div class="metric"><b id="m-ttft">-</b><span>첫 글자 (화면 기준)</span></div>
    <div class="metric"><b id="m-sttft">-</b><span>첫 글자 (서버 기준)</span></div>
    <div class="metric"><b id="m-total">-</b><span>전체 시간</span></div>
    <div class="metric"><b id="m-route">-</b><span>갈림길</span></div>
  </div>
  <div id="answer"></div>
  <details id="d-cite" open><summary>출처</summary><ol id="cites"></ol></details>
  <details><summary>진행 과정</summary><ul id="detail"></ul></details>
</main>
<script>
const $ = (id) => document.getElementById(id);
const NAMES = {first:"먼저 검색", route:"갈림길", decompose:"개념 나누기", retrieve_multi:"개념별 검색", rewrite:"질문 바꾸기",
               retrieve:"검색", grade:"조각 확인", generate:"답하기", check:"근거 확인"};
const sec = (x) => (x == null ? "-" : Number(x).toFixed(2) + "초");
function chip(text, on) { const c = document.createElement("span"); c.className = "chip" + (on ? " on" : ""); c.textContent = text; $("steps").appendChild(c); }
function li(parent, html) { const e = document.createElement("li"); e.innerHTML = html; parent.appendChild(e); }
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

$("q").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("f").requestSubmit(); } });
$("f").addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = $("q").value.trim(); if (!question) return;
  for (const id of ["steps", "answer", "cites", "detail"]) $(id).innerHTML = "";
  for (const id of ["m-ttft", "m-sttft", "m-total", "m-route"]) $(id).textContent = "-";
  $("go").disabled = true; chip("보내는 중", true);
  const t0 = performance.now(); let first = null;
  try {
    const res = await fetch("/ask/stream", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({question})});
    if (res.status === 503) {                        // EXAONE이 없으면 검색 결과만 보여 준다
      const hits = await (await fetch("/search", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({question, top_k:5})})).json();
      $("steps").innerHTML = ""; chip("EXAONE 없음 · 검색만", true);
      $("m-total").textContent = sec((performance.now() - t0) / 1000); $("m-route").textContent = "search";
      $("answer").textContent = "EXAONE 서버가 연결되지 않아 답은 쓰지 못했어요. 질문에 가장 맞는 노트 조각 5개를 보여 드려요.";
      hits.forEach((h, i) => li($("cites"), `[${i + 1}] ${esc(h.title)} › ${esc(h.heading)} <span class="src">${h.score}</span><div class="src">${esc(h.text.slice(0, 200))}…</div>`));
      $("go").disabled = false; return;
    }
    if (!res.ok) { const j = await res.json().catch(() => ({})); throw new Error(j.detail || res.statusText); }
    const reader = res.body.getReader(), dec = new TextDecoder(); let buf = "";
    while (true) {
      const {value, done} = await reader.read(); if (done) break;
      buf += dec.decode(value, {stream:true});
      let i; while ((i = buf.indexOf("\\n\\n")) >= 0) {
        const block = buf.slice(0, i); buf = buf.slice(i + 2);
        const line = block.split("\\n").find((l) => l.startsWith("data: ")); if (!line) continue;
        const ev = JSON.parse(line.slice(6));
        if (ev.type === "step" && $("steps").firstChild?.textContent === "보내는 중") $("steps").innerHTML = "";
        if (ev.type === "step") chip(`${NAMES[ev.node] || ev.node} ${ev.t.toFixed(2)}s`, false);
        else if (ev.type === "token") {
          if (first === null) { first = (performance.now() - t0) / 1000; $("m-ttft").textContent = sec(first); $("m-sttft").textContent = sec(ev.t); }
          $("answer").textContent += ev.text;
        }
        else if (ev.type === "restart") { $("answer").textContent = ""; chip("답 다시 쓰는 중", true); }
        else if (ev.type === "error") throw new Error(ev.message);
        else if (ev.type === "done") show(ev);
      }
    }
  } catch (err) { $("answer").innerHTML = `<span class="err">${esc(err.message)}</span>`; }
  $("go").disabled = false;
});
function show(ev) {
  $("answer").textContent = ev.answer;
  $("m-total").textContent = sec(ev.seconds); $("m-sttft").textContent = sec(ev.ttft);
  $("m-route").textContent = ev.route || "-";
  chip(ev.grounded ? "근거 확인 통과" : "근거 확인 실패", ev.grounded);
  for (const c of ev.citations) li($("cites"), `[${c.n}] ${esc(c.title)} › ${esc(c.heading)}<div class="src">${esc(c.source_path)}</div>`);
  if (!ev.citations.length) li($("cites"), "인용한 출처가 없어요.");
  li($("detail"), `검색어: ${ev.queries.map(esc).join(" / ")}`);
  if (ev.top_score != null) li($("detail"), `리랭커 1위 점수: ${ev.top_score}`);
  if (ev.check_reason) li($("detail"), `근거 확인: ${esc(ev.check_reason)}`);
  const used = new Set(ev.relevant.map((d) => d.title + d.heading));
  ev.docs.forEach((d, i) => li($("detail"), `[${i + 1}] ${used.has(d.title + d.heading) ? "✅" : "▫️"} ${esc(d.title)} › ${esc(d.heading)} <span class="src">${d.score ?? ""}</span>`));
}
</script></body></html>"""
