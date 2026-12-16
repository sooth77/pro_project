"""반출한 평가 결과를 로컬 Langfuse에 올린다 (Mac에서 실행).

Colab에서 rag/eval_offline.py로 만든 결과 폴더를 내려받은 뒤 실행한다.
1. 반출 검사: run_manifest.json의 SHA-256과 파일이 같은지, 질문 파일이 Mac의 것과 같은지 확인
2. 데이터셋: 질문 136개를 Langfuse 데이터셋에 등록(이미 있으면 그대로 둠)
3. 실행 하나를 데이터셋 실행(experiment run)으로 올림
   - 질문마다 기록(trace) 하나, 그 안에 단계(span)와 EXAONE 호출(generation)
   - 질문마다 점수(scores.jsonl), 실행 전체 점수(run_scores.json)
   - 답 내용 채점(rag/judge.py)을 했으면 그 점수도 함께(judge_manifest.json의 SHA-256으로 검사)

    .venv/bin/python -m rag.langfuse_upload --run-dir ~/Downloads/runs/exaone4-p1 --dry-run   # 검사만
    .venv/bin/python -m rag.langfuse_upload --run-dir ~/Downloads/runs/exaone4-p1

환경 변수: LANGFUSE_BASE_URL, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY (rag/SERVING.md 3번)
폐쇄망 원칙에 따라 Langfuse 주소가 localhost가 아니면 멈춘다(--allow-remote로만 풀림).

알아 둘 점: 기록이 올라가는 시각은 업로드한 시각이다. Colab에서 실제로 걸린 시간은
각 단계와 호출의 metadata(start, end, first_token)와 점수(ttft_seconds, total_seconds)에 있다.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
SETS = {"original": "eval_questions.json", "paraphrase": "eval_questions_paraphrase.json",
        "multi": "eval_questions_multi.json"}
SET_NAMES = {"original": "원래 질문", "paraphrase": "다르게 말한 질문", "multi": "여러 개념 연결 질문"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fail(msg):
    print(f"멈춤: {msg}")
    sys.exit(1)


def check_files(run_dir, manifest):
    bad = [f for f, h in manifest["files"].items() if not (run_dir / f).exists() or sha256(run_dir / f) != h]
    if bad:
        fail("반출 검사 실패. 파일이 없거나 내용이 바뀌었어요: " + ", ".join(bad))
    for name, h in manifest["inputs"].items():
        if sha256(ROOT / "rag" / SETS[name]) != h:
            fail(f"질문 파일이 Colab에서 쓴 것과 달라요: rag/{SETS[name]}")
    print(f"반출 검사 통과: 파일 {len(manifest['files'])}개, 질문 파일 {len(manifest['inputs'])}개")


def load_jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def load_judge(run_dir, item_scores, run_scores):
    """rag/judge.py의 결과가 있으면 검사한 뒤 점수에 더한다."""
    path = run_dir / "judge_manifest.json"
    if not path.exists():
        print("답 내용 채점 결과 없음 (rag/judge.py를 돌리지 않은 실행)")
        return None
    jm = json.loads(path.read_text(encoding="utf-8"))
    bad = [f for f, h in jm["files"].items() if not (run_dir / f).exists() or sha256(run_dir / f) != h]
    if bad:
        fail("답 내용 채점 결과가 바뀌었어요: " + ", ".join(bad))
    if sha256(run_dir / "answers.jsonl") != jm["answers_sha256"]:
        fail("채점한 답(answers.jsonl)이 지금 파일과 달라요. 다시 채점하세요.")
    kp = ROOT / "rag" / "eval_keypoints.csv"
    if kp.exists() and sha256(kp) != jm["keypoints_sha256"]:
        fail("채점표(rag/eval_keypoints.csv)가 채점할 때와 달라요. 'python -m rag.judge grade'로 다시 채점하세요.")
    rows = load_jsonl(run_dir / "judge_scores.jsonl")
    stale = [r["question"][:30] for r in rows if r.get("kp_stale")]
    if stale:
        fail(f"채점표가 바뀐 뒤 다시 채점하지 않은 답이 {len(stale)}개 있어요(예: {stale[0]}). 다시 채점하세요.")
    for r in rows:
        extra = r["scores"] + [{"name": "keypoints_reviewed", "value": float(bool(r.get("kp_reviewed"))),
                                "comment": "사람이 검토한 채점표로 채점함 (1/0)"}]
        item_scores.setdefault((r["set"], r["question"]), []).extend(extra)
    for p in load_jsonl(run_dir / "judge_pair.jsonl"):
        item_scores.setdefault((p["set"], p["question"]), []).append(
            {"name": "pair_win", "value": p["value"],
             "comment": f"두 흐름 비교에서 이 흐름의 결과 (이김 1, 같음 0.5, 짐 0) · 판정 {p['picks']}"})
    run_scores.extend(json.loads((run_dir / "judge_run_scores.json").read_text(encoding="utf-8")))
    print(f"답 내용 채점 검사 통과: Judge {jm['judge'].get('repo') or jm['judge'].get('path')} · 지시문 {jm['judge_version']}")
    return jm


def read_keypoints():
    """채점표가 있으면 데이터셋의 정답 칸에 함께 넣는다(Langfuse 화면에서 요점을 보며 비교)."""
    path = ROOT / "rag" / "eval_keypoints.csv"
    if not path.exists():
        return {}
    import csv
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {(r["kp_set"], r["kp_key"]): {"keypoints": [r[f"요점{i}"] for i in range(1, 5) if r.get(f"요점{i}")],
                                             "reviewed": r.get("검토", "").strip() == "완료"}
                for r in csv.DictReader(f)}


def load_run(run_dir):
    recs = {}
    for r in load_jsonl(run_dir / "answers.jsonl"):
        key = (r["set"], r["question"])
        if "error" not in r or key not in recs or "error" in recs[key]:
            recs[key] = r
    item_scores = {(s["set"], s["question"]): s["scores"] for s in load_jsonl(run_dir / "scores.jsonl")}
    run_scores = json.loads((run_dir / "run_scores.json").read_text(encoding="utf-8"))
    return recs, item_scores, run_scores


def questions(sets):
    out = []
    for s in sets:
        for q in json.loads((ROOT / "rag" / SETS[s]).read_text(encoding="utf-8")):
            if q.get("expected_sources"):
                out.append({"set": s, **q})
    return out


def item_id(dataset, q):
    return "q-" + hashlib.sha1(f"{dataset}|{q['set']}|{q['question']}".encode()).hexdigest()[:20]


def main():
    ap = argparse.ArgumentParser(description="평가 결과를 로컬 Langfuse에 올린다")
    ap.add_argument("--run-dir", required=True, help="Colab에서 내려받은 결과 폴더")
    ap.add_argument("--dataset", default="study-rag-eval", help="Langfuse 데이터셋 이름")
    ap.add_argument("--experiment", default=None, help="실험 이름(기본: 모델 이름)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="검사와 요약만 하고 올리지 않는다")
    ap.add_argument("--allow-remote", action="store_true", help="localhost가 아닌 Langfuse에도 올린다")
    a = ap.parse_args()

    run_dir = Path(a.run_dir).expanduser()
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    check_files(run_dir, manifest)
    recs, item_scores, run_scores = load_run(run_dir)
    judge = load_judge(run_dir, item_scores, run_scores)
    sets = list(manifest["inputs"])
    qs = [q for q in questions(sets) if (q["set"], q["question"]) in recs]
    ok = {k: r for k, r in recs.items() if "error" not in r}
    g = manifest.get("offline_guard", {})
    print(f"실행 {manifest['run_id']} · 흐름 {manifest.get('flow', 'base')} · 모델 {manifest['llm'].get('repo') or manifest['llm'].get('served_name')} · "
          f"지시문 {manifest['prompt_version']}")
    print(f"질문 {len(qs)}개 (오류 {len(recs) - len(ok)}개) · 외부 접속 차단 기록 {g.get('blocked', '?')}건")
    for s in run_scores:
        if s["name"].startswith(("all/", "judge/test/")):
            print(f"  {s['name']:28s} {s['value']}")
    if a.dry_run:
        print("--dry-run: 올리지 않고 끝냅니다.")
        return

    base = os.environ.get("LANGFUSE_BASE_URL") or os.environ.get("LANGFUSE_HOST")
    if not (base and os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")):
        fail("LANGFUSE_BASE_URL, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY를 먼저 넣어 주세요 (rag/SERVING.md 3번).")
    if urlparse(base).hostname not in ("localhost", "127.0.0.1", "::1") and not a.allow_remote:
        fail(f"Langfuse 주소가 이 컴퓨터가 아니에요: {base}. 폐쇄망 원칙상 멈춥니다.")

    from langfuse import Evaluation, get_client
    lf = get_client()

    # 1. 데이터셋과 질문 (id가 같으면 덮어쓰므로 여러 번 실행해도 늘어나지 않는다)
    try:
        lf.get_dataset(a.dataset)
    except Exception:
        lf.create_dataset(name=a.dataset, description="자습 노트 RAG 평가 질문 (원래 · 다르게 말한 · 여러 개념 질문)")
    kps = read_keypoints()
    for q in questions(sets):
        kp = kps.get(("multi" if q["set"] == "multi" else "original",
                      q.get("paraphrase_of") if q["set"] == "paraphrase" else q["question"]), {})
        lf.create_dataset_item(dataset_name=a.dataset, id=item_id(a.dataset, q),
                               input={"set": q["set"], "question": q["question"]},
                               expected_output={"sources": q["expected_sources"],
                                                "required_sources": q.get("required_sources"),
                                                "sections": q.get("expected_sections", []),
                                                "keypoints": kp.get("keypoints"),
                                                "keypoints_reviewed": kp.get("reviewed")},
                               metadata={"set_name": SET_NAMES[q["set"]], "concepts": q.get("concepts")})
    dataset = lf.get_dataset(a.dataset)
    items = [it for it in dataset.items if (it.input["set"], it.input["question"]) in ok]
    print(f"데이터셋 '{a.dataset}': 질문 {len(dataset.items)}개, 이번에 올릴 질문 {len(items)}개")

    # 2. 질문마다: 저장해 둔 결과를 그대로 기록으로 옮긴다(EXAONE을 다시 부르지 않는다)
    def task(*, item, **kwargs):
        r = ok[(item.input["set"], item.input["question"])]
        calls = (r.get("trace") or {}).get("llm_calls", [])
        for step in (r.get("trace") or {}).get("steps", []):
            with lf.start_as_current_observation(name=step["node"], as_type="span",
                                                 output=step["output"],
                                                 metadata={"start": step["start"], "end": step["end"],
                                                           "seconds": round(step["end"] - step["start"], 3)}):
                for c in [c for c in calls if c["node"] == step["node"] and step["start"] <= c["start"] <= step["end"]]:
                    usage = {k: v for k, v in (c.get("usage") or {}).items() if v is not None}
                    with lf.start_as_current_observation(
                            name=f"exaone · {step['node']}", as_type="generation",
                            model=c.get("model") or manifest["llm"].get("repo"),
                            input=c["input"], output=c.get("output") or c.get("error"),
                            usage_details=usage or None,
                            metadata={"start": c["start"], "first_token": c["first_token"], "end": c["end"]}):
                        pass
        return {"answer": r["answer"], "citations": r["citations"], "queries": r["queries"],
                "route": r.get("route"), "top_score": r.get("top_score")}

    # 3. 점수: Colab에서 계산해 둔 값을 그대로 붙인다
    names = sorted({s["name"] for ss in item_scores.values() for s in ss})

    def make_evaluator(name):
        def evaluator(*, input, **kwargs):
            for s in item_scores.get((input["set"], input["question"]), []):
                if s["name"] == name:
                    return Evaluation(name=name, value=s["value"], comment=s["comment"])
            return []
        evaluator.__name__ = name
        return evaluator

    def run_evaluator(*, item_results, **kwargs):
        return [Evaluation(name=s["name"], value=s["value"], comment=s["comment"]) for s in run_scores]

    flow = manifest.get("flow", "base")
    meta = {"run_id": manifest["run_id"], "flow": flow, "prompt_version": manifest["prompt_version"],
            "llm": json.dumps(manifest["llm"], ensure_ascii=False),
            "retrieval": json.dumps(manifest["retrieval"], ensure_ascii=False),
            "versions": json.dumps(manifest["versions"], ensure_ascii=False),
            "offline_guard_blocked": str(g.get("blocked")), "finished_at": manifest["finished_at"]}
    if judge:
        meta["judge"] = json.dumps({"model": judge["judge"], "version": judge["judge_version"],
                                    "keypoints_reviewed": judge["keypoints_reviewed"]}, ensure_ascii=False)
    result = lf.run_experiment(
        name=a.experiment or f"{(manifest['llm'].get('repo') or 'rag').split('/')[-1]} · {flow}",
        run_name=manifest["run_id"],
        description=f"Colab 파일 모드 · 흐름 {flow} · 지시문 {manifest['prompt_version']} · 질문 {len(items)}개",
        data=items, task=task,
        evaluators=[make_evaluator(n) for n in names],
        run_evaluators=[run_evaluator],
        max_concurrency=a.concurrency, metadata=meta)
    lf.flush()
    print(f"올리기 완료: 실행 '{manifest['run_id']}'. Langfuse 화면 > Datasets > {a.dataset} 에서 확인하세요.")
    try:
        print(result.format())
    except Exception:
        pass


if __name__ == "__main__":
    main()
