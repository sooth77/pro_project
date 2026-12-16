"""LangGraph 흐름 평가: 질문 바꾸기를 넣었을 때 검색이 좋아지는지, 답이 노트에 근거하는지.

    python -m rag.eval_graph                          # 원래 질문 58개 + 다르게 말한 질문 58개
    python -m rag.eval_graph --sets paraphrase --limit 5
    python -m rag.eval_graph --out-dir /content/drive/MyDrive/rag_runs/run1

질문 하나가 끝날 때마다 answers.jsonl에 한 줄씩 저장한다. 중간에 끊겨도 같은 --out-dir로 다시 실행하면
끝난 질문은 건너뛰고 이어서 한다. 마지막에 summary.json / summary.txt / answers.md를 만든다.

비교하는 두 가지
    지금 검색   질문 그대로 하이브리드 + 리랭커 (rag/eval.py의 마지막 설정과 같음)
    LangGraph  질문 바꾸기 → 검색 → 조각 확인 → (다시 검색) 의 마지막 검색 결과
"""
import argparse
import json
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from rag import prompts, tracing
from rag.eval import first_hit_rank, first_section_rank, mrr, nfc, paired_ci
from rag.graph import RAG, TOP_K
from rag.retrieval import ROOT

SETS = {"original": "eval_questions.json", "paraphrase": "eval_questions_paraphrase.json"}
SET_NAMES = {"original": "원래 질문", "paraphrase": "다르게 말한 질문"}


def load(sets, limit):
    out = []
    for s in sets:
        qs = json.loads((ROOT / "rag" / SETS[s]).read_text(encoding="utf-8"))
        qs = [q for q in qs if q.get("expected_sources")][: limit or None]
        out += [{"set": s, **q} for q in qs]
    return out


def ranks(hits, q):
    note = first_hit_rank(hits, q["expected_sources"])
    sec = first_section_rank(hits, q["expected_sections"]) if q.get("expected_sections") else None
    return note, sec


def run_one(rag, q, run_id):
    rec = {"set": q["set"], "question": q["question"], "expected_sources": q["expected_sources"]}
    with rag.search_lock:
        base = rag.retriever.search(q["question"], mode="hybrid", rerank=True, top_k=TOP_K)
    rec["base_note"], rec["base_section"] = ranks(base, q)
    out = rag.ask(q["question"], tags=["eval", q["set"]], session_id=run_id)
    rec["graph_note"], rec["graph_section"] = ranks(out["docs"], q)
    exp = {nfc(e) for e in q["expected_sources"]}
    has_exp = lambda d: bool(exp & {nfc(s) for s in d["sources"]})
    rec.update({
        "queries": out["queries"], "rounds": out["rounds"], "answers": out["answers"],
        "relevant": len(out["relevant"]), "relevant_has_expected": any(map(has_exp, out["relevant"])),
        "answer": out["answer"], "not_found": out["answer"].strip() == prompts.NOT_FOUND,
        "grounded": out.get("grounded"), "check_reason": out.get("check_reason", ""),
        "citations": out["citations"],
        "cites_expected": any(nfc(c["source_path"]) in exp or
                              has_exp(out["relevant"][c["n"] - 1]) for c in out["citations"]),
        "seconds": out["seconds"],
        "docs": [{"title": d["title"], "heading": d["heading"], "source_path": d["source_path"],
                  "relevant": d in out["relevant"]} for d in out["docs"]],
    })
    return rec


def summarize(recs, set_name):
    rs = [r for r in recs if r["set"] == set_name and "error" not in r]
    if not rs:
        return None
    n = len(rs)
    sec = rs
    row = {"질문 세트": SET_NAMES[set_name], "질문 수": n, "오류": sum(1 for r in recs if r["set"] == set_name and "error" in r)}
    for label, key in (("지금 검색", "base"), ("LangGraph", "graph")):
        nr = [r[f"{key}_note"] for r in rs]
        sr = [r[f"{key}_section"] for r in sec]
        row[label] = {"정답 노트 1위": sum(1 for x in nr if x == 1), "정답 노트 5위 안": sum(1 for x in nr if x),
                      "노트 MRR": round(mrr(nr), 3), "정답 절 5위 안": sum(1 for x in sr if x),
                      "절 MRR": round(mrr(sr), 3)}
    row["노트 MRR 차이(LangGraph - 지금, 95%구간)"] = paired_ci([r["base_note"] for r in rs], [r["graph_note"] for r in rs])
    row["절 MRR 차이(LangGraph - 지금, 95%구간)"] = paired_ci([r["base_section"] for r in rs], [r["graph_section"] for r in rs])
    row["다시 검색한 질문"] = sum(1 for r in rs if r["rounds"] > 1)
    row["맞는 조각에 정답 노트가 있음"] = sum(1 for r in rs if r["relevant_has_expected"])
    row["모른다고 답함"] = sum(1 for r in rs if r["not_found"])
    row["근거 확인 통과"] = sum(1 for r in rs if r["grounded"])
    row["다시 쓴 답"] = sum(1 for r in rs if r["answers"] > 1)
    row["정답 노트를 출처로 인용"] = sum(1 for r in rs if r["cites_expected"])
    row["질문당 초(평균)"] = round(sum(r["seconds"] for r in rs) / n, 1)
    return row


def report_text(rows, meta):
    lines = [f"모델 {meta['model']} · 지시문 {meta['prompt_version']} · {meta['finished_at']}", ""]
    for row in rows:
        n = row["질문 수"]
        lines += [f"## {row['질문 세트']} ({n}개, 오류 {row['오류']}개)", "",
                  "| | 지금 검색 | LangGraph |", "|:--|--:|--:|"]
        for k in row["지금 검색"]:
            lines.append(f"| {k} | {row['지금 검색'][k]} | {row['LangGraph'][k]} |")
        lines.append("")
        for k, v in row.items():
            if k in ("질문 세트", "질문 수", "오류", "지금 검색", "LangGraph"):
                continue
            lines.append(f"- {k}: {v}" + ("" if isinstance(v, (tuple, list, float)) or "초" in k else f"/{n}"))
        lines.append("")
    return "\n".join(lines)


def answers_md(recs):
    out = ["# 답 모아 보기 (직접 읽고 확인용)", ""]
    for i, r in enumerate(recs, 1):
        if "error" in r:
            out += [f"## {i}. [{SET_NAMES[r['set']]}] {r['question']}", "", f"오류: {r['error']}", ""]
            continue
        flag = lambda x: "-" if x is None else f"{x}위"
        out += [f"## {i}. [{SET_NAMES[r['set']]}] {r['question']}", "",
                f"- 정답 노트: {', '.join(r['expected_sources'])}",
                f"- 정답 노트 순위: 지금 검색 {flag(r['base_note'])} → LangGraph {flag(r['graph_note'])}",
                f"- 검색어: {' / '.join(r['queries'][1:])}",
                f"- 검색 {r['rounds']}번, 맞는 조각 {r['relevant']}개, 근거 확인 "
                f"{'통과' if r['grounded'] else '실패'} ({r['check_reason']}), {r['seconds']}초", "",
                r["answer"], ""]
        out += [f"  [{c['n']}] {c['title']} > {c['heading']}" for c in r["citations"]] + [""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", choices=list(SETS), default=list(SETS))
    ap.add_argument("--limit", type=int, default=0, help="세트마다 앞에서부터 이만큼만(0이면 전부)")
    ap.add_argument("--workers", type=int, default=1, help="동시에 돌릴 질문 수(vLLM은 여러 요청을 함께 처리)")
    ap.add_argument("--out-dir", default=str(ROOT / "rag" / "runs" / time.strftime("%Y%m%d-%H%M")))
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / "answers.jsonl"
    done = {}
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "error" not in r:
                done[(r["set"], r["question"])] = r
    qs = load(a.sets, a.limit)
    rag = RAG()
    run_id = out_dir.name
    model = getattr(rag.llm, "model_name", type(rag.llm).__name__)
    recs = [done[(q["set"], q["question"])] for q in qs if (q["set"], q["question"]) in done]
    todo = [q for q in qs if (q["set"], q["question"]) not in done]
    write_lock, counter = threading.Lock(), [len(recs)]

    def work(q):
        try:
            rec = run_one(rag, q, run_id)
        except Exception as e:                          # 한 질문이 실패해도 멈추지 않는다
            rec = {"set": q["set"], "question": q["question"], "expected_sources": q["expected_sources"],
                   "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
        with write_lock:
            recs.append(rec)
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            counter[0] += 1
            status = rec.get("error") or (f"노트 {rec['base_note']}→{rec['graph_note']}위, "
                                          f"근거 {'통과' if rec['grounded'] else '실패'}, {rec['seconds']}초")
            print(f"[{counter[0]}/{len(qs)}] {SET_NAMES[q['set']]} | {q['question'][:40]} | {status}", flush=True)

    if done:
        print(f"이미 끝난 질문 {len(recs)}개는 건너뜀")
    t0 = time.time()
    try:
        with ThreadPoolExecutor(max_workers=max(1, a.workers)) as pool:
            for f in as_completed([pool.submit(work, q) for q in todo]):
                f.result()
        print(f"이번 실행 {len(todo)}개, {round(time.time() - t0)}초")
    finally:
        tracing.flush()
        rag.retriever.close()

    order = {(q["set"], q["question"]): i for i, q in enumerate(qs)}
    recs.sort(key=lambda r: order.get((r["set"], r["question"]), 1e9))
    meta = {"model": model, "prompt_version": prompts.PROMPT_VERSION, "finished_at": time.strftime("%Y-%m-%d %H:%M")}
    rows = [x for x in (summarize(recs, s) for s in a.sets) if x]
    (out_dir / "summary.json").write_text(json.dumps({"meta": meta, "summary": rows}, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    text = report_text(rows, meta)
    (out_dir / "summary.txt").write_text(text, encoding="utf-8")
    (out_dir / "answers.md").write_text(answers_md(recs), encoding="utf-8")
    print("\n" + text)
    print(f"저장한 곳: {out_dir}")


if __name__ == "__main__":
    main()
