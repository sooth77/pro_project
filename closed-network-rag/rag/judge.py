"""답 내용 채점 (LLM Judge).

EXAONE이 쓴 답을 다른 모델(기본: Qwen3.8-27B 4비트)이 노트 기준으로 채점한다.
Judge는 OpenAI 호환 주소(vLLM)로만 부른다. 표준 라이브러리만 써서 Mac에서도, 폐쇄망에서도 그대로 돈다.

    1. 채점표 초안    python -m rag.judge keypoints
                      → rag/eval_keypoints.csv (질문마다 요점 2~4개, 검토 칸은 비어 있음)
       검토           CSV를 열어 요점을 고치고 '검토' 칸에 '완료'를 적는다
    2. 답 채점        python -m rag.judge grade --run-dir runs/x/base --run-dir runs/x/fast
                      → 실행 폴더마다 judge_scores.jsonl, judge_run_scores.json, judge_manifest.json
    3. 두 흐름 비교   python -m rag.judge compare --base runs/x/base --fast runs/x/fast
                      → 순서를 바꿔 두 번 묻고, 두 번 다 같은 쪽을 고를 때만 승리로 친다
    4. 보고서         python -m rag.judge report --base runs/x/base --fast runs/x/fast
    5. 사람 채점      python -m rag.judge human-sheet --base ... --fast ... --n 40
                      python -m rag.judge agree --base ... --fast ...

조정용(dev)과 시험용(test)
    세트마다 앞 15개(모두 45개)는 갈림길 기준값(RAG_FAST_HIGH=0.5)을 정할 때 결과를 본 질문이다.
    그 질문의 점수는 좋게 나오기 쉬우므로 'dev'로 따로 떼고, 대표 숫자는 처음 보는 91개('test')로 낸다.

채점표 공유
    '다르게 말한 질문'은 원래 질문을 바꿔 쓴 것(paraphrase_of)이라 원래 질문의 채점표를 같이 쓴다.
    그래서 채점표는 원래 질문 58개 + 여러 개념 질문 20개 = 78개다.

환경 변수
    JUDGE_BASE_URL   기본 http://127.0.0.1:8002/v1
    JUDGE_MODEL      vLLM에 올린 이름. 기본 judge
    JUDGE_REPO       모델 저장소 이름(기록용)
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import time
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SETS = {"original": "eval_questions.json", "paraphrase": "eval_questions_paraphrase.json",
        "multi": "eval_questions_multi.json"}
SET_NAMES = {"original": "원래 질문", "paraphrase": "다르게 말한 질문", "multi": "여러 개념 연결 질문"}
DEV_PER_SET = 15                 # 세트마다 앞 15개 = 기준값을 정할 때 본 질문
KEYPOINTS_CSV = ROOT / "rag" / "eval_keypoints.csv"
MAX_KEYPOINTS = 4
NOTE_CHARS = 6000                # 지시문에 넣는 정답 절 본문의 최대 글자 수
JUDGE_VERSION = "judge.1"
NOT_FOUND = "노트에서 답을 찾지 못했어요."
VERDICT = {"있음": 1.0, "일부": 0.5, "없음": 0.0}
nfc = lambda s: unicodedata.normalize("NFC", s)


# ------------------------------------------------------------------ 공통
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def questions():
    """평가 질문 136개. eval_graph.load와 같은 순서·같은 거르기. 질문마다 split과 채점표 키를 붙인다."""
    out = []
    for s, f in SETS.items():
        qs = [q for q in json.loads((ROOT / "rag" / f).read_text(encoding="utf-8")) if q.get("expected_sources")]
        for i, q in enumerate(qs):
            kp_key = q.get("paraphrase_of") if s == "paraphrase" else q["question"]
            out.append({**q, "set": s, "index": i, "split": "dev" if i < DEV_PER_SET else "test",
                        "kp_set": "multi" if s == "multi" else "original", "kp_key": kp_key})
    return out


def resplit(rows):
    """split은 저장된 값 대신 지금 규칙(DEV_PER_SET)으로 다시 붙인다."""
    split = {(q["set"], q["question"]): q["split"] for q in questions()}
    for r in rows:
        r["split"] = split.get((r["set"], r["question"]), r.get("split"))
    return rows


def refresh(rows, table):
    """검토 여부는 지금 채점표에서 다시 읽는다. 채점표가 바뀌었는데 다시 채점하지 않은 답은 stale로 표시."""
    qs = {(q["set"], q["question"]): q for q in questions()}
    for r in rows:
        q = qs.get((r["set"], r["question"]))
        kp = table.get((q["kp_set"], q["kp_key"])) if q else None
        r["kp_reviewed"] = bool(kp and kp["reviewed"])
        r["kp_stale"] = not kp or kp_hash(kp["keypoints"]) != r.get("kp_hash")
    return rows


def latest_answers(run_dir):
    """answers.jsonl에서 질문마다 마지막 기록(오류 아닌 것 우선)."""
    recs = {}
    for r in load_jsonl(Path(run_dir) / "answers.jsonl"):
        key = (r["set"], r["question"])
        if "error" not in r or key not in recs or "error" in recs[key]:
            recs[key] = r
    return {k: r for k, r in recs.items() if "error" not in r}


# ------------------------------------------------------------------ 정답 절 본문
def section_title(src):
    """rag/retrieval.py와 같은 규칙: 번호로 시작하는 첫 소제목, 없으면 첫 소제목."""
    h = src["headers"]
    levels = [h[k] for k in sorted(h) if k != "h1"]
    for t in levels:
        if re.match(r"\s*\d", t):
            return t
    return levels[0] if levels else h.get("h1", "")


class Notes:
    def __init__(self):
        manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
        path = ROOT / manifest["prepared_path"] / "chunks.jsonl"
        self.chunks = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def text(self, q, limit=NOTE_CHARS):
        """정답 절의 조각을 노트 순서대로 이어 붙인다. 절이 없으면 정답 노트의 앞부분."""
        want = {(nfc(p), t) for p, t in q.get("expected_sections") or []}
        picked = [c for c in self.chunks
                  if want & {(nfc(s["source_path"]), section_title(s)) for s in c["sources"]}]
        if not picked:
            notes = {nfc(p) for p in q["expected_sources"]}
            picked = [c for c in self.chunks if nfc(c["source_path"]) in notes][:6]
        parts, seen, size = [], set(), 0
        for c in picked:
            if c["chunk_id"] in seen:
                continue
            seen.add(c["chunk_id"])
            block = f"[{c['title']} > {c['heading']}]\n{c['text']}"
            if size + len(block) > limit and parts:
                break
            parts.append(block)
            size += len(block)
        return "\n\n".join(parts)


# ------------------------------------------------------------------ Judge 호출
class Judge:
    def __init__(self, base_url=None, model=None, timeout=300):
        self.base = (base_url or os.environ.get("JUDGE_BASE_URL", "http://127.0.0.1:8002/v1")).rstrip("/")
        self.model = model or os.environ.get("JUDGE_MODEL", "judge")
        self.timeout = timeout
        self.json_mode = os.environ.get("JUDGE_JSON_MODE", "1") == "1"

    def info(self):
        try:
            data = json.load(urllib.request.urlopen(self.base + "/models", timeout=10))["data"][0]
            return {"served_name": data.get("id"), "path": data.get("root"), "max_model_len": data.get("max_model_len")}
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}

    def ask(self, system, user, max_tokens=900):
        body = {"model": self.model, "temperature": 0, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                # Qwen 계열: 생각(thinking) 모드를 끈다. 채점은 짧은 JSON만 받는다
                "chat_template_kwargs": {"enable_thinking": False}}
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        last = None
        for attempt in range(3):
            req = urllib.request.Request(self.base + "/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                out = json.load(urllib.request.urlopen(req, timeout=self.timeout))
                text = out["choices"][0]["message"]["content"] or ""
                return parse_json(text), text
            except Exception as e:                      # 형식 오류나 일시 오류는 두 번까지 다시 묻는다
                last = e
                time.sleep(1 + attempt)
        raise RuntimeError(f"Judge 응답을 읽지 못함: {type(last).__name__}: {last}")


def parse_json(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("JSON이 없음: " + text[:120])
    return json.loads(text[start:end + 1])


# ------------------------------------------------------------------ 지시문
KP_SYSTEM = ("너는 RAG 평가용 채점표를 만드는 조교다. 주어진 노트 내용만 근거로 쓰고, "
             "노트에 없는 내용은 절대 넣지 않는다. 반드시 JSON 하나만 출력한다.")


def kp_user(q, notes_text):
    multi = q["set"] == "multi"
    rules = [
        f"- 이 질문에 제대로 답하려면 꼭 들어가야 하는 내용을 요점 2~{MAX_KEYPOINTS}개로 써라.",
        "- 요점 하나는 한 문장으로, 노트의 용어를 써서 구체적으로 써라. 예시나 코드 이름보다 원리를 우선한다.",
        "- 질문이 묻지 않은 내용, 노트에 없는 내용은 쓰지 마라.",
    ]
    if multi:
        rules.append(f"- 이 질문은 개념 {', '.join(q.get('concepts') or [])}을(를) 잇는다. 개념마다 요점을 하나 이상 쓰고, "
                     "마지막 요점은 개념 사이의 관계를 쓴다.")
    return (f"질문: {q['question']}\n\n노트 내용:\n{notes_text}\n\n규칙:\n" + "\n".join(rules) +
            '\n\n출력 형식: {"keypoints": ["요점1", "요점2"]}')


GRADE_SYSTEM = ("너는 RAG 답변을 채점하는 심사위원이다. 노트 내용과 채점 요점만 기준으로 판단한다. "
                "너의 배경지식으로 정답을 바꾸지 않는다. 반드시 JSON 하나만 출력한다.")


def grade_user(q, notes_text, keypoints, answer):
    multi = q["set"] == "multi"
    kp = "\n".join(f"{i}. {k}" for i, k in enumerate(keypoints, 1))
    rules = [
        "- 요점마다 답에 그 뜻이 담겼는지 판정한다: '있음'(뜻이 맞게 담김), '일부'(일부만 맞거나 모호함), '없음'.",
        "- 표현이 달라도 뜻이 같으면 '있음'이다. 출처 번호 [1] 같은 표시는 무시한다.",
        "- wrong: 노트와 어긋나는 주장이 하나라도 있으면 true. 노트에 없는 설명이라도 노트와 모순되지 않으면 false.",
        "- reason은 30자 안으로 짧게 쓴다.",
    ]
    schema = '{"points": [{"n": 1, "verdict": "있음", "reason": "..."}], "wrong": false, "wrong_reason": ""'
    if multi:
        rules.append("- links: 개념 사이의 관계(어떻게 이어지는지)를 설명했으면 true.")
        schema += ', "links": true'
    schema += "}"
    return (f"질문: {q['question']}\n\n노트 내용:\n{notes_text}\n\n채점 요점:\n{kp}\n\n답:\n{answer}\n\n"
            "규칙:\n" + "\n".join(rules) + f"\n\n출력 형식: {schema}")


PAIR_SYSTEM = ("너는 같은 질문에 대한 두 답을 비교하는 심사위원이다. 노트 내용과 채점 요점만 기준으로 판단한다. "
               "반드시 JSON 하나만 출력한다.")


def pair_user(q, notes_text, keypoints, a, b):
    kp = "\n".join(f"{i}. {k}" for i, k in enumerate(keypoints, 1))
    return (f"질문: {q['question']}\n\n노트 내용:\n{notes_text}\n\n채점 요점:\n{kp}\n\n답 A:\n{a}\n\n답 B:\n{b}\n\n"
            "규칙:\n- 채점 요점을 더 정확하고 빠짐없이 담은 답을 고른다.\n"
            "- 노트와 어긋나는 내용이 있으면 크게 감점한다.\n"
            "- 길이, 말투, 순서는 보지 않는다. 차이가 거의 없으면 '같음'이다.\n"
            "- reason은 30자 안으로 짧게 쓴다.\n\n"
            '출력 형식: {"winner": "A", "reason": "..."}   (winner는 "A", "B", "같음" 중 하나)')


# ------------------------------------------------------------------ 채점표 CSV
KP_FIELDS = ["kp_set", "kp_key", "split", "질문", "요점1", "요점2", "요점3", "요점4", "검토", "메모"]


def read_keypoints(path=KEYPOINTS_CSV):
    path = Path(path)
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        kps = [r.get(f"요점{i}", "").strip() for i in range(1, MAX_KEYPOINTS + 1)]
        out[(r["kp_set"], r["kp_key"])] = {"keypoints": [k for k in kps if k],
                                           "reviewed": r.get("검토", "").strip() in ("완료", "o", "O", "y", "Y"),
                                           "row": r}
    return out


def write_keypoints(table, path=KEYPOINTS_CSV):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:     # BOM: Numbers·Excel에서 한글이 깨지지 않게
        w = csv.DictWriter(f, fieldnames=KP_FIELDS)
        w.writeheader()
        for row in table:
            w.writerow({k: row.get(k, "") for k in KP_FIELDS})


def kp_hash(keypoints):
    return hashlib.sha1("\n".join(keypoints).encode()).hexdigest()[:12]


def cmd_keypoints(a):
    judge, notes = Judge(), Notes()
    existing = read_keypoints(a.out)
    groups = {}
    for q in questions():
        if q["set"] != "paraphrase":
            groups.setdefault((q["kp_set"], q["kp_key"]), q)
    todo = [q for k, q in groups.items() if a.redo or not existing.get(k, {}).get("keypoints")]
    print(f"채점표 {len(groups)}개 중 새로 쓸 것 {len(todo)}개 (Judge {judge.base}, {judge.model})")

    def work(q):
        data, _ = judge.ask(KP_SYSTEM, kp_user(q, notes.text(q)), max_tokens=700)
        kps = [str(k).strip() for k in data.get("keypoints", []) if str(k).strip()][:MAX_KEYPOINTS]
        return (q["kp_set"], q["kp_key"]), kps

    results = {}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i, (key, kps) in enumerate(pool.map(work, todo), 1):
            results[key] = kps
            print(f"[{i}/{len(todo)}] {key[1][:40]} · 요점 {len(kps)}개", flush=True)
    table = []
    for key, q in groups.items():
        old = existing.get(key, {}).get("row", {})
        kps = results.get(key) or existing.get(key, {}).get("keypoints", [])
        row = {"kp_set": key[0], "kp_key": key[1], "split": q["split"], "질문": q["question"],
               "검토": "" if key in results else old.get("검토", ""), "메모": old.get("메모", "")}
        row.update({f"요점{i}": (kps[i - 1] if i <= len(kps) else "") for i in range(1, MAX_KEYPOINTS + 1)})
        table.append(row)
    write_keypoints(table, a.out)
    n_test = sum(1 for r in table if r["split"] == "test")
    print(f"저장: {a.out} · 시험용 {n_test}개는 검토 후 '검토' 칸에 '완료'를 적어 주세요")


# ------------------------------------------------------------------ 답 채점
def grade_one(judge, notes_text, q, kp, answer):
    if answer.strip() == NOT_FOUND:              # 모른다고 답함: 요점 0, 틀린 내용 없음
        points = [{"n": i, "verdict": "없음", "reason": "답하지 않음"} for i in range(1, len(kp) + 1)]
        data = {"points": points, "wrong": False, "wrong_reason": "", "links": False if q["set"] == "multi" else None}
    else:
        data, _ = judge.ask(GRADE_SYSTEM, grade_user(q, notes_text, kp, answer))
    verdicts = {int(p.get("n", 0)): str(p.get("verdict", "")).strip() for p in data.get("points", [])}
    vals = [VERDICT.get(verdicts.get(i, "없음"), 0.0) for i in range(1, len(kp) + 1)]
    scores = [
        {"name": "answer_coverage", "value": round(sum(vals) / len(vals), 4),
         "comment": "채점 요점을 답에 담은 비율 (있음 1, 일부 0.5, 없음 0의 평균)"},
        {"name": "answer_wrong", "value": float(bool(data.get("wrong"))),
         "comment": "노트와 어긋나는 내용이 있음 (1/0). 낮을수록 좋음" + (f" · {data.get('wrong_reason')}" if data.get("wrong") else "")},
    ]
    if q["set"] == "multi":
        scores.append({"name": "answer_links", "value": float(bool(data.get("links"))),
                       "comment": "개념 사이의 관계를 설명함 (1/0)"})
    return {"verdicts": [verdicts.get(i, "없음") for i in range(1, len(kp) + 1)], "judge": data, "scores": scores}


def cmd_grade(a):
    judge, notes = Judge(), Notes()
    table = read_keypoints(a.keypoints)
    if not table:
        sys.exit(f"채점표가 없어요: {a.keypoints}. 먼저 'python -m rag.judge keypoints'를 실행하세요.")
    qs = {(q["set"], q["question"]): q for q in questions()}
    for run_dir in map(Path, a.run_dir):
        recs = latest_answers(run_dir)
        out = run_dir / "judge_scores.jsonl"
        done = {(r["set"], r["question"]): r for r in load_jsonl(out)}
        jobs = []
        for key, rec in recs.items():
            q = qs.get(key)
            kp = table.get((q["kp_set"], q["kp_key"])) if q else None
            if not kp or not kp["keypoints"]:
                continue
            prev = done.get(key)
            if prev and prev["kp_hash"] == kp_hash(kp["keypoints"]) and prev["judge_version"] == JUDGE_VERSION \
                    and prev["answer_sha"] == hashlib.sha1(rec["answer"].encode()).hexdigest()[:12]:
                continue                                # 채점표와 답이 그대로면 다시 채점하지 않는다
            jobs.append((q, kp, rec))
        print(f"{run_dir}: 답 {len(recs)}개 중 채점할 것 {len(jobs)}개", flush=True)

        def work(job):
            q, kp, rec = job
            g = grade_one(judge, notes.text(q), q, kp["keypoints"], rec["answer"])
            return {"set": q["set"], "question": q["question"], "split": q["split"],
                    "kp_hash": kp_hash(kp["keypoints"]), "kp_reviewed": kp["reviewed"],
                    "answer_sha": hashlib.sha1(rec["answer"].encode()).hexdigest()[:12],
                    "judge_version": JUDGE_VERSION, **g}

        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            for i, r in enumerate(pool.map(work, jobs), 1):
                done[(r["set"], r["question"])] = r
                cov = next(s["value"] for s in r["scores"] if s["name"] == "answer_coverage")
                print(f"  [{i}/{len(jobs)}] {SET_NAMES[r['set']]} | {r['question'][:36]} | 요점 {cov:.2f} · {r['verdicts']}",
                      flush=True)
        rows = [done[k] for k in sorted(done, key=lambda k: (list(SETS).index(k[0]), qs[k]["index"] if k in qs else 0))
                if k in recs]
        with out.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        write_judge_run(run_dir, judge, a.keypoints)


def write_judge_run(run_dir, judge, keypoints_path):
    """실행 전체 점수와 judge_manifest.json(파일 SHA-256 포함)을 다시 쓴다."""
    rows = refresh(resplit(load_jsonl(run_dir / "judge_scores.jsonl")), read_keypoints(keypoints_path))
    if rows:                                            # 검토 여부·split을 지금 기준으로 고쳐 다시 쓴다
        with (run_dir / "judge_scores.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    pairs = resplit(load_jsonl(run_dir / "judge_pair.jsonl"))
    run = run_scores(rows, pairs)
    (run_dir / "judge_run_scores.json").write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    files = [f for f in ("judge_scores.jsonl", "judge_pair.jsonl", "judge_run_scores.json") if (run_dir / f).exists()]
    old = {}
    if (run_dir / "judge_manifest.json").exists():
        old = json.loads((run_dir / "judge_manifest.json").read_text(encoding="utf-8"))
    manifest = {
        "judge_version": JUDGE_VERSION,
        "judge": {"repo": os.environ.get("JUDGE_REPO", old.get("judge", {}).get("repo", "")), **judge.info()},
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "answers_sha256": sha256(run_dir / "answers.jsonl"),
        "keypoints_sha256": sha256(keypoints_path),
        "keypoints_reviewed": sum(1 for v in read_keypoints(keypoints_path).values() if v["reviewed"]),
        "dev_per_set": DEV_PER_SET,
        "files": {f: sha256(run_dir / f) for f in files},
    }
    if "error" in manifest["judge"] and old.get("judge"):
        manifest["judge"] = old["judge"]                # Mac에서 다시 쓸 때는 Colab의 모델 정보를 그대로 둔다
    (run_dir / "judge_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def _score(r, name):
    for s in r.get("scores", []):
        if s["name"] == name:
            return s["value"]
    return None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def run_scores(rows, pairs=()):
    """split(dev/test/all)과 세트별 평균. 대표 숫자는 test."""
    out = []
    groups = {"all": rows, "dev": [r for r in rows if r["split"] == "dev"],
              "test": [r for r in rows if r["split"] == "test"]}
    for s in SETS:
        groups[f"test-{s}"] = [r for r in rows if r["split"] == "test" and r["set"] == s]
    for g, rs in groups.items():
        if not rs:
            continue
        for name, key, comment in [("coverage_mean", "answer_coverage", "채점 요점을 담은 비율 평균"),
                                   ("wrong_rate", "answer_wrong", "노트와 어긋나는 내용이 있는 답의 비율"),
                                   ("links_rate", "answer_links", "여러 개념 질문: 관계를 설명한 비율")]:
            v = _mean([_score(r, key) for r in rs])
            if v is not None:
                out.append({"name": f"judge/{g}/{name}", "value": v,
                            "comment": f"Judge · {g} · {comment} · 답 {len(rs)}개"})
        reviewed = sum(1 for r in rs if r.get("kp_reviewed"))
        out.append({"name": f"judge/{g}/keypoints_reviewed", "value": round(reviewed / len(rs), 4),
                    "comment": f"Judge · {g} · 사람이 검토한 채점표로 채점한 비율"})
    for g in ("all", "dev", "test"):
        ps = [p for p in pairs if g == "all" or p["split"] == g]
        if ps:
            out.append({"name": f"judge/{g}/pair_win_rate", "value": _mean([p["value"] for p in ps]),
                        "comment": f"두 흐름 비교 · {g} · 이 흐름이 이긴 비율(같음 0.5) · 질문 {len(ps)}개"})
            out.append({"name": f"judge/{g}/pair_consistent_rate", "value": _mean([float(p["consistent"]) for p in ps]),
                        "comment": f"두 흐름 비교 · {g} · 순서를 바꿔도 같은 판정이 나온 비율"})
    return out


# ------------------------------------------------------------------ 두 흐름 비교
def cmd_compare(a):
    judge, notes = Judge(), Notes()
    table = read_keypoints(a.keypoints)
    qs = {(q["set"], q["question"]): q for q in questions()}
    base, fast = latest_answers(a.base), latest_answers(a.fast)
    keys = [k for k in base if k in fast and k in qs and table.get((qs[k]["kp_set"], qs[k]["kp_key"]), {}).get("keypoints")]
    print(f"두 흐름에 모두 답이 있는 질문 {len(keys)}개를 비교합니다", flush=True)

    def work(k):
        q, kp = qs[k], table[(qs[k]["kp_set"], qs[k]["kp_key"])]["keypoints"]
        nt = notes.text(q)
        ab, ba = base[k]["answer"], fast[k]["answer"]
        first_base = int(hashlib.sha1(k[1].encode()).hexdigest(), 16) % 2 == 0   # 처음 보여 줄 순서도 섞는다(재현 가능)
        order = [("base", "fast"), ("fast", "base")] if first_base else [("fast", "base"), ("base", "fast")]
        picks = []
        for x, y in order:
            ans = {"base": ab, "fast": ba}
            if ab.strip() == ba.strip():
                picks.append("same")
                continue
            data, _ = judge.ask(PAIR_SYSTEM, pair_user(q, nt, kp, ans[x], ans[y]), max_tokens=200)
            w = str(data.get("winner", "")).strip()
            picks.append(x if w == "A" else y if w == "B" else "same")
        final = picks[0] if picks[0] == picks[1] else "same"
        return {"set": q["set"], "question": q["question"], "split": q["split"], "picks": picks,
                "winner": final, "consistent": picks[0] == picks[1]}

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        results = list(pool.map(work, keys))
    for run_dir, me in ((Path(a.base), "base"), (Path(a.fast), "fast")):
        with (run_dir / "judge_pair.jsonl").open("w", encoding="utf-8") as f:
            for r in results:
                v = 1.0 if r["winner"] == me else 0.5 if r["winner"] == "same" else 0.0
                f.write(json.dumps({**r, "flow": me, "value": v}, ensure_ascii=False) + "\n")
        write_judge_run(run_dir, judge, a.keypoints)
    w = {x: sum(1 for r in results if r["winner"] == x) for x in ("fast", "base", "same")}
    print(f"fast 승 {w['fast']} · base 승 {w['base']} · 같음 {w['same']} · 순서를 바꿔도 같은 판정 "
          f"{sum(r['consistent'] for r in results)}/{len(results)}")


# ------------------------------------------------------------------ 보고서
def bootstrap_diff(a, b, n_boot=5000, seed=0):
    """짝지은 차이(b - a)의 평균과 부트스트랩 95% 구간."""
    d = [y - x for x, y in zip(a, b)]
    if not d:
        return None
    rng, n = random.Random(seed), len(d)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return round(sum(d) / n, 3), round(boots[int(0.025 * n_boot)], 3), round(boots[int(0.975 * n_boot)], 3)


def cmd_report(a):
    table = read_keypoints(a.keypoints)
    base = {(r["set"], r["question"]): r for r in refresh(resplit(load_jsonl(Path(a.base) / "judge_scores.jsonl")), table)}
    fast = {(r["set"], r["question"]): r for r in refresh(resplit(load_jsonl(Path(a.fast) / "judge_scores.jsonl")), table)}
    pairs = resplit(load_jsonl(Path(a.fast) / "judge_pair.jsonl"))
    lines = ["# 답 내용 채점 결과", "",
             f"Judge 지시문 {JUDGE_VERSION} · 조정용(dev)은 세트마다 앞 {DEV_PER_SET}개, 시험용(test)은 나머지", ""]
    lines += ["| 묶음 | 지표 | base | fast | 차이 (fast − base) [95% 구간] |", "|---|---|--:|--:|---|"]
    for g in ("test", "dev", "all"):
        keys = [k for k in base if k in fast and (g == "all" or base[k]["split"] == g)]
        for name, label in [("answer_coverage", "요점 반영률"), ("answer_wrong", "틀린 내용 비율"), ("answer_links", "관계 설명 비율")]:
            ks = [k for k in keys if _score(base[k], name) is not None and _score(fast[k], name) is not None]
            if not ks:
                continue
            xb, xf = [_score(base[k], name) for k in ks], [_score(fast[k], name) for k in ks]
            ci = bootstrap_diff(xb, xf)
            lines.append(f"| {g} ({len(ks)}) | {label} | {_mean(xb):.3f} | {_mean(xf):.3f} | "
                         f"{ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}] |")
    if pairs:
        lines += ["", "| 묶음 | fast 승 | base 승 | 같음 | 순서를 바꿔도 같은 판정 |", "|---|--:|--:|--:|--:|"]
        for g in ("test", "dev", "all"):
            ps = [p for p in pairs if g == "all" or p["split"] == g]
            if ps:
                c = {x: sum(1 for p in ps if p["winner"] == x) for x in ("fast", "base", "same")}
                lines.append(f"| {g} ({len(ps)}) | {c['fast']} | {c['base']} | {c['same']} | "
                             f"{sum(p['consistent'] for p in ps) / len(ps):.0%} |")
    reviewed = [r["kp_reviewed"] for r in fast.values() if r["split"] == "test"]
    if reviewed:
        lines += ["", f"시험용 답 중 사람이 검토한 채점표로 채점한 비율: {sum(reviewed) / len(reviewed):.0%}"]
    stale = sum(r["kp_stale"] for r in list(base.values()) + list(fast.values()))
    if stale:
        lines += [f"주의: 채점표가 바뀐 뒤 다시 채점하지 않은 답이 {stale}개 있어요. grade를 다시 실행하세요."]
    text = "\n".join(lines) + "\n"
    out = Path(a.out) if a.out else Path(a.fast).parent / "judge_report.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"저장: {out}")


# ------------------------------------------------------------------ 사람 채점
HUMAN_FIELDS = ["번호", "질문", "답", "요점1", "판정1", "요점2", "판정2", "요점3", "판정3", "요점4", "판정4",
                "틀린내용", "메모"]


def cmd_human_sheet(a):
    """시험용 질문에서 무작위로 고른 답을 흐름을 숨기고 내보낸다. 판정 칸: 1(있음) 0.5(일부) 0(없음)."""
    table = read_keypoints(a.keypoints)
    qs = {(q["set"], q["question"]): q for q in questions()}
    runs = {"base": latest_answers(a.base), "fast": latest_answers(a.fast)}
    pool = {}
    for flow, recs in runs.items():
        for k, rec in recs.items():
            q = qs.get(k)
            kp = table.get((q["kp_set"], q["kp_key"])) if q else None
            if q and q["split"] == "test" and kp and kp["keypoints"] and (kp["reviewed"] or a.allow_draft):
                pool.setdefault(flow, []).append((k, rec, kp["keypoints"]))
    rng = random.Random(a.seed)
    picked = []
    for flow in ("base", "fast"):
        items = sorted(pool.get(flow, []), key=lambda x: (x[0][0], qs[x[0]]["index"]))
        picked += [(flow, *x) for x in rng.sample(items, min(a.n // 2, len(items)))]
    rng.shuffle(picked)
    rows, key = [], []
    for i, (flow, k, rec, kps) in enumerate(picked, 1):
        row = {"번호": i, "질문": k[1], "답": rec["answer"]}
        for j in range(1, MAX_KEYPOINTS + 1):
            row[f"요점{j}"] = kps[j - 1] if j <= len(kps) else ""
        rows.append(row)
        key.append({"번호": i, "flow": flow, "set": k[0], "question": k[1]})
    with Path(a.out).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HUMAN_FIELDS)
        w.writeheader()
        w.writerows(rows)
    Path(a.out).with_suffix(".key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {a.out} ({len(rows)}개). 어느 흐름의 답인지는 {Path(a.out).with_suffix('.key.json').name}에만 있어요.")
    if len(rows) < a.n:
        print(f"검토를 마친 시험용 채점표가 부족해서 {len(rows)}개만 골랐어요.")


def wilson(k, n, z=1.96):
    if not n:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return round(c - h, 3), round(c + h, 3)


def cmd_agree(a):
    key = json.loads(Path(a.sheet).with_suffix(".key.json").read_text(encoding="utf-8"))
    with Path(a.sheet).open(encoding="utf-8-sig", newline="") as f:
        human = {int(r["번호"]): r for r in csv.DictReader(f)}
    judged = {"base": {(r["set"], r["question"]): r for r in load_jsonl(Path(a.base) / "judge_scores.jsonl")},
              "fast": {(r["set"], r["question"]): r for r in load_jsonl(Path(a.fast) / "judge_scores.jsonl")}}
    to_val = {"1": 1.0, "0.5": 0.5, ".5": 0.5, "0": 0.0, "있음": 1.0, "일부": 0.5, "없음": 0.0}
    point_same = point_n = wrong_same = wrong_n = 0
    cov_diff, rows = [], []
    for k in key:
        h, j = human.get(k["번호"]), judged[k["flow"]].get((k["set"], k["question"]))
        if not h or not j:
            continue
        hv = [to_val.get(h.get(f"판정{i}", "").strip()) for i in range(1, len(j["verdicts"]) + 1)]
        if any(v is None for v in hv):
            continue                                    # 아직 다 채우지 않은 줄은 건너뛴다
        jv = [VERDICT.get(v, 0.0) for v in j["verdicts"]]
        point_same += sum(x == y for x, y in zip(hv, jv))
        point_n += len(hv)
        cov_diff.append(abs(sum(hv) / len(hv) - sum(jv) / len(jv)))
        hw = h.get("틀린내용", "").strip()
        if hw in ("0", "1"):
            wrong_n += 1
            wrong_same += float(hw) == _score(j, "answer_wrong")
        rows.append(k["번호"])
    if not rows:
        sys.exit("채운 줄이 없어요. 판정 칸(1 / 0.5 / 0)과 틀린내용 칸(1 / 0)을 채워 주세요.")
    res = {"answers": len(rows),
           "point_agreement": round(point_same / point_n, 3), "point_agreement_ci": wilson(point_same, point_n),
           "coverage_abs_diff_mean": round(sum(cov_diff) / len(cov_diff), 3),
           "wrong_agreement": round(wrong_same / wrong_n, 3) if wrong_n else None,
           "wrong_agreement_ci": wilson(wrong_same, wrong_n) if wrong_n else None}
    res["pass"] = bool(res["coverage_abs_diff_mean"] <= 0.15 and (res["wrong_agreement"] or 0) >= 0.85)
    out = Path(a.sheet).with_name("judge_agreement.json")
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"사람이 채점한 답 {res['answers']}개")
    print(f"  요점 판정 일치 {res['point_agreement']:.0%} (95% 구간 {res['point_agreement_ci'][0]:.0%}~{res['point_agreement_ci'][1]:.0%})")
    print(f"  요점 반영률 차이 평균 {res['coverage_abs_diff_mean']:.3f} (기준 0.15 이하)")
    if res["wrong_agreement"] is not None:
        print(f"  틀린 내용 판정 일치 {res['wrong_agreement']:.0%} (기준 85% 이상, 95% 구간 "
              f"{res['wrong_agreement_ci'][0]:.0%}~{res['wrong_agreement_ci'][1]:.0%})")
    print("  → 통과" if res["pass"] else "  → 기준 미달: 채점 규칙을 고치거나 다른 Judge(Gemma 4)로 다시 돌려 보세요")
    print(f"저장: {out}")


# ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="답 내용 채점 (LLM Judge)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("keypoints", help="채점표 초안 쓰기")
    p.add_argument("--out", default=str(KEYPOINTS_CSV))
    p.add_argument("--redo", action="store_true", help="이미 있는 요점도 다시 쓴다")
    p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("grade", help="답 채점")
    p.add_argument("--run-dir", action="append", required=True)
    p.add_argument("--keypoints", default=str(KEYPOINTS_CSV))
    p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("compare", help="두 흐름의 답을 나란히 비교")
    p.add_argument("--base", required=True)
    p.add_argument("--fast", required=True)
    p.add_argument("--keypoints", default=str(KEYPOINTS_CSV))
    p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("report", help="채점 결과 표")
    p.add_argument("--base", required=True)
    p.add_argument("--fast", required=True)
    p.add_argument("--keypoints", default=str(KEYPOINTS_CSV))
    p.add_argument("--out", default="")
    p = sub.add_parser("human-sheet", help="사람이 채점할 표 만들기")
    p.add_argument("--base", required=True)
    p.add_argument("--fast", required=True)
    p.add_argument("--keypoints", default=str(KEYPOINTS_CSV))
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-draft", action="store_true", help="검토하지 않은 채점표도 쓴다")
    p.add_argument("--out", default="human_grades.csv")
    p = sub.add_parser("agree", help="사람 채점과 Judge 채점 비교")
    p.add_argument("--sheet", default="human_grades.csv")
    p.add_argument("--base", required=True)
    p.add_argument("--fast", required=True)
    a = ap.parse_args()
    {"keypoints": cmd_keypoints, "grade": cmd_grade, "compare": cmd_compare, "report": cmd_report,
     "human-sheet": cmd_human_sheet, "agree": cmd_agree}[a.cmd](a)


if __name__ == "__main__":
    main()
