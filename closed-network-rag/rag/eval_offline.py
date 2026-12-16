"""폐쇄망 흉내 평가 (파일 모드).

rag/eval_graph.py의 평가를 그대로 돌리되, 다음을 더 남긴다.
- 단계별 기록: 질문 바꾸기 → 검색 → 조각 확인 → 답하기 → 근거 확인, 단계마다 걸린 시간
- EXAONE 호출 기록: 지시문, 답, 토큰 수, 첫 토큰까지 걸린 시간
- 첫 글자 시간(TTFT): 질문을 받고 답의 첫 글자가 나오기까지
- 점수(rag/scores.py)와 실행 정보(run_manifest.json, 파일별 SHA-256)

Langfuse에는 보내지 않는다. 결과 폴더를 Mac으로 옮긴 뒤 rag/langfuse_upload.py로 올린다.

    python -m rag.eval_offline --out-dir /content/drive/MyDrive/study-rag/runs/run1 --workers 8
    python -m rag.eval_offline --out-dir ... --limit 5            # 작게 먼저
    (그 밖의 옵션은 rag/eval_graph.py와 같다: --sets, --limit, --workers)
"""
import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.request
from importlib import metadata
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler

from rag import eval_graph, prompts, scores
from rag.graph import RAG
from rag.retrieval import ROOT, RERANKER

_local = threading.local()
eval_graph.SETS.setdefault("multi", "eval_questions_multi.json")
eval_graph.SET_NAMES.setdefault("multi", "여러 개념 연결 질문")
PACKAGES = ("vllm", "torch", "transformers", "sentence-transformers", "qdrant-client", "langgraph",
            "langchain-core", "langchain-openai", "openai", "kiwipiepy", "rank-bm25")


class Recorder(BaseCallbackHandler):
    """질문 하나 동안 EXAONE 호출을 모두 적는다. 시간은 질문 시작부터 잰 초."""

    def __init__(self, t0):
        self.t0, self.calls, self.order = t0, {}, []

    def _now(self):
        return round(time.perf_counter() - self.t0, 3)

    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        self.calls[run_id] = {"node": (metadata or {}).get("langgraph_node"), "start": self._now(),
                              "first_token": None, "end": None,
                              "input": [{"role": m.type, "content": m.content} for m in messages[0]]}
        self.order.append(run_id)

    def on_llm_new_token(self, token, *, run_id, **kwargs):
        c = self.calls.get(run_id)
        if c is not None and c["first_token"] is None and token:
            c["first_token"] = self._now()

    def on_llm_end(self, response, *, run_id, **kwargs):
        c = self.calls.get(run_id)
        if c is None:
            return
        gen = response.generations[0][0]
        msg = getattr(gen, "message", None)
        usage = getattr(msg, "usage_metadata", None) or {}
        c.update(end=self._now(), output=gen.text,
                 usage={"input": usage.get("input_tokens"), "output": usage.get("output_tokens")},
                 model=(getattr(msg, "response_metadata", None) or {}).get("model_name"))

    def on_llm_error(self, error, *, run_id, **kwargs):
        c = self.calls.get(run_id)
        if c is not None:
            c.update(end=self._now(), error=f"{type(error).__name__}: {error}")


def brief(delta):
    """단계가 바꾼 값을 기록용으로 줄인다(조각 본문은 빼고 제목만)."""
    out = {}
    for k, v in delta.items():
        if k in ("docs", "relevant", "first"):
            out[k] = [{"chunk_id": d["chunk_id"], "title": d["title"], "heading": d["heading"],
                       "score": d.get("score")} for d in v]
        else:
            out[k] = v
    return out


class Traced:
    """흐름은 그대로 두고, 답하기 모델을 스트리밍으로 불러서 첫 토큰 시간과 단계별 기록을 남긴다."""
    prompt_version = prompts.PROMPT_VERSION

    def __init__(self, retriever=None, llm=None):
        if llm is None:
            from rag.llm import make_llm
            llm = make_llm(streaming=True, stream_usage=True)
        super().__init__(retriever, llm)

    def ask(self, question, tags=None, session_id=None):
        t0 = time.perf_counter()
        rec = Recorder(t0)
        config = {"run_name": "rag", "recursion_limit": 25, "callbacks": [rec],
                  "metadata": {"prompt_version": self.prompt_version}}
        state, steps, last = {"question": question}, [], 0.0
        for update in self.graph.stream({"question": question}, config=config, stream_mode="updates"):
            now = round(time.perf_counter() - t0, 3)
            for node, delta in (update or {}).items():
                delta = delta or {}
                steps.append({"node": node, "start": last, "end": now, "output": brief(delta)})
                state.update(delta)
            last = now
        out = state
        out["seconds"] = round(time.perf_counter() - t0, 2)
        relevant = out.get("relevant", [])
        out["citations"] = [
            {"n": int(k), **{f: relevant[int(k) - 1][f] for f in ("title", "heading", "source_path")}}
            for k in sorted(set(re.findall(r"\[(\d+)\]", out.get("answer", ""))), key=int)
            if 1 <= int(k) <= len(relevant)
        ]
        calls = [rec.calls[r] for r in rec.order]
        first = [c["first_token"] for c in calls if c["node"] == "generate" and c["first_token"] is not None]
        out["ttft"] = first[0] if first else out["seconds"]      # 모른다고 답하면 그 답이 나온 시간
        _local.trace = {"steps": steps, "llm_calls": calls}
        _local.ttft, _local.n_calls = out["ttft"], len(calls)
        _local.doc_sources = [d["sources"] for d in out.get("docs", [])]
        _local.route = {k: out.get(k) for k in ROUTE_KEYS if k in out}
        return out


class TracedRAG(Traced, RAG):
    pass


def traced_fast():
    from rag.graph_fast import FAST_VERSION, FastRAG

    class TracedFastRAG(Traced, FastRAG):
        prompt_version = FAST_VERSION
    return TracedFastRAG


FLOWS = {"base": lambda: TracedRAG, "fast": traced_fast}
ROUTE_KEYS = ("route", "top_score", "notes_in_top", "subqueries")

_run_one = eval_graph.run_one


def required_recall(q, doc_sources):
    """필요한 개념(노트 묶음) 중 상위 문서에서 찾은 비율. 여러 개념 질문에만 있다."""
    groups = q.get("required_sources")
    if not groups:
        return None
    found = {eval_graph.nfc(s) for ss in doc_sources for s in ss}
    return round(sum(1 for g in groups if found & {eval_graph.nfc(p) for p in g}) / len(groups), 4)


def run_one(rag, q, run_id):
    _local.trace, _local.ttft, _local.n_calls, _local.doc_sources, _local.route = None, None, None, [], {}
    rec = _run_one(rag, q, run_id)
    rec.update(_local.route)
    rec.update(ttft=_local.ttft, llm_calls=_local.n_calls, trace=_local.trace,
               required_recall=required_recall(q, _local.doc_sources))
    if q.get("required_sources"):
        rec["required_sources"] = q["required_sources"]
    return rec


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def llm_info():
    base = os.environ.get("RAG_LLM_BASE_URL", "http://localhost:8000/v1").rstrip("/")
    try:
        data = json.load(urllib.request.urlopen(base + "/models", timeout=5))["data"][0]
        return {"served_name": data.get("id"), "path": data.get("root"), "max_model_len": data.get("max_model_len")}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def versions():
    out = {"python": sys.version.split()[0]}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out


def guard_summary(path):
    if not path or not Path(path).exists():
        return {"enabled": os.environ.get("OFFLINE_GUARD") == "1", "blocked": 0, "destinations": []}
    rows = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    dests = sorted({f"{r['kind']} {':'.join(r['address'])} ({r['program'][:40]})" for r in rows})
    return {"enabled": os.environ.get("OFFLINE_GUARD") == "1", "blocked": len(rows), "destinations": dests}


def latest(out_dir):
    """answers.jsonl에서 질문마다 마지막 기록만 남긴다(이어서 돌린 경우 대비)."""
    recs = {}
    for line in (out_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        key = (r["set"], r["question"])
        if "error" not in r or key not in recs or "error" in recs[key]:
            recs[key] = r
    return list(recs.values())


def write_scores(out_dir):
    recs = latest(out_dir)
    with (out_dir / "scores.jsonl").open("w", encoding="utf-8") as f:
        for r in recs:
            if "error" not in r:
                f.write(json.dumps({"set": r["set"], "question": r["question"], "scores": scores.item_scores(r)},
                                   ensure_ascii=False) + "\n")
    run = scores.run_scores(recs)
    (out_dir / "run_scores.json").write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["| 점수 | 값 | 설명 |", "|:--|--:|:--|"] + [f"| {s['name']} | {s['value']} | {s['comment']} |" for s in run]
    (out_dir / "scores_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return run


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--out-dir", default=str(ROOT / "rag" / "runs" / time.strftime("%Y%m%d-%H%M")))
    ap.add_argument("--flow", choices=list(FLOWS), default="base", help="base: 기존 흐름, fast: 빠른 흐름")
    ap.add_argument("--llm-repo", default=os.environ.get("RAG_LLM_REPO", ""), help="vLLM에 올린 모델 이름(기록용)")
    a, rest = ap.parse_known_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    guard_log = os.environ.get("OFFLINE_GUARD_LOG", "")
    started = time.strftime("%Y-%m-%d %H:%M:%S")

    rag_cls = FLOWS[a.flow]()
    eval_graph.RAG, eval_graph.run_one = rag_cls, run_one
    sys.argv = [sys.argv[0], "--out-dir", str(out_dir), *rest]
    eval_graph.main()

    run = write_scores(out_dir)
    emb = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    files = ["answers.jsonl", "summary.json", "summary.txt", "answers.md", "scores.jsonl", "run_scores.json",
             "scores_summary.txt"]
    if guard_log and Path(guard_log).exists() and Path(guard_log).resolve().parent == out_dir.resolve():
        files.append(Path(guard_log).name)
    manifest = {
        "run_id": f"{out_dir.parent.name}-{out_dir.name}", "started_at": started, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": rest,
        "llm": {"repo": a.llm_repo, **llm_info()},
        "retrieval": {"embedding_model": emb.get("embedding_model"), "embedding_revision": emb.get("model_revision"),
                      "reranker": RERANKER},
        "flow": a.flow,
        "prompt_version": rag_cls.prompt_version,
        "versions": versions(),
        "offline_guard": guard_summary(guard_log),
        "inputs": {name: sha256(ROOT / "rag" / f) for name, f in eval_graph.SETS.items()},
        "files": {f: sha256(out_dir / f) for f in files if (out_dir / f).exists()},
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + (out_dir / "scores_summary.txt").read_text(encoding="utf-8"))
    g = manifest["offline_guard"]
    print(f"외부 접속 차단 기록: {g['blocked']}건" + "".join(f"\n  - {d}" for d in g["destinations"]))
    print(f"반출할 폴더: {out_dir}")


if __name__ == "__main__":
    main()
