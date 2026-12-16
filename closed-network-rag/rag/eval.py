"""검색 설정별 적중률 비교.

    .venv/bin/python -m rag.eval                      # 기본 평가 질문(validation/retrieval-smoke.json)
    .venv/bin/python -m rag.eval rag/eval_questions.json
    .venv/bin/python -m rag.eval rag/eval_questions.json --configs base   # 기존 5가지 설정만
    .venv/bin/python -m rag.eval --download           # 처음 한 번: 모델 내려받기 허용

질문 파일 형식: [{"question": ..., "expected_sources": [노트 경로, ...],
                 "expected_sections": [[노트 경로, 절 제목], ...]}, ...] 또는 retrieval-smoke.json 형식.
노트 적중 = 상위 k개 결과 중 하나라도 기대 노트에서 나온 것.
절 적중  = 상위 k개 결과 중 하나라도 기대 절(소제목)에서 나온 것. expected_sections가 있는 질문만 센다.
MRR = 첫 적중 순위의 역수 평균.
차이 신뢰구간 = 같은 질문을 짝지어 다시 뽑는 부트스트랩(1만 번)으로 구한 기준 설정 대비 MRR 차이의 95% 구간.
"""
import argparse
import json
import random
import sys
import time
import unicodedata
from pathlib import Path

from rag.retrieval import ROOT, Retriever

BASE = [
    ("의미 검색만 (기존)", dict(mode="dense", rerank=False)),
    ("키워드 검색만", dict(mode="keyword", rerank=False)),
    ("하이브리드", dict(mode="hybrid", rerank=False)),
    ("의미 검색 + 리랭커", dict(mode="dense", rerank=True)),
    ("하이브리드 + 리랭커", dict(mode="hybrid", rerank=True)),
]
NEW = [
    ("의미 검색만 (처음 설정)", dict(mode="dense", rerank=False)),
    ("하이브리드", dict(mode="hybrid", rerank=False)),
    ("하이브리드 + 리랭커 (이전: 후보 30·32비트·1024)", dict(mode="hybrid", rerank=True,
                                                    rerank_k=30, fp16=False, max_length=1024)),
    ("하이브리드 + 리랭커 (새: 후보 10·16비트·512)", dict(mode="hybrid", rerank=True)),
]
nfc = lambda s: unicodedata.normalize("NFC", s)


def first_hit_rank(hits, expected):
    exp = {nfc(e) for e in expected}
    for i, h in enumerate(hits, 1):
        if exp & {nfc(s) for s in h["sources"]}:
            return i
    return None


def first_section_rank(hits, expected_sections):
    exp = {(nfc(p), t) for p, t in expected_sections}
    for i, h in enumerate(hits, 1):
        if exp & {tuple(x) for x in h["sections"]}:
            return i
    return None


def mrr(ranks):
    return sum(1 / x for x in ranks if x) / len(ranks)


def paired_ci(a, b, n_boot=10000, seed=0):
    """질문별 역순위 a, b의 평균 차이(b - a)와 부트스트랩 95% 구간."""
    ra = [1 / x if x else 0.0 for x in a]
    rb = [1 / x if x else 0.0 for x in b]
    d = [y - x for x, y in zip(ra, rb)]
    rng, n = random.Random(seed), len(d)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return round(sum(d) / n, 3), round(boots[int(0.025 * n_boot)], 3), round(boots[int(0.975 * n_boot)], 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("questions", nargs="?", default=str(ROOT / "validation" / "retrieval-smoke.json"))
    ap.add_argument("--fetch-k", type=int, default=30)
    ap.add_argument("--configs", choices=["base", "new"], default="new")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "rag" / "eval_result.json"))
    a = ap.parse_args()
    configs = BASE if a.configs == "base" else NEW
    data = json.loads(Path(a.questions).read_text(encoding="utf-8"))
    qs = data["results"] if isinstance(data, dict) else data
    qs = [q for q in qs if q.get("expected_sources")]
    sec_qs = [q["question"] for q in qs if q.get("expected_sections")]

    r = Retriever(local_only=not a.download)
    for _, cfg in configs:                                        # 모델 준비(시간 측정에서 제외)
        r.search(qs[0]["question"], **cfg)
    report, detail = [], {q["question"]: {} for q in qs}
    note_ranks, sec_ranks = {}, {}
    for name, cfg in configs:
        ranks, sranks, t0 = [], [], time.time()
        for q in qs:
            hits = r.search(q["question"], top_k=10, fetch_k=a.fetch_k, **cfg)
            rank = first_hit_rank(hits, q["expected_sources"])
            ranks.append(rank)
            d = {"노트": rank}
            if q.get("expected_sections"):
                srank = first_section_rank(hits, q["expected_sections"])
                sranks.append(srank)
                d["절"] = srank
            detail[q["question"]][name] = d
        n = len(qs)
        note_ranks[name], sec_ranks[name] = ranks, sranks
        row = {"설정": name, **{f"적중@{k}": sum(1 for x in ranks if x and x <= k) for k in (1, 3, 5, 10)},
               "MRR": round(mrr(ranks), 3)}
        if sranks:
            row.update({f"절@{k}": sum(1 for x in sranks if x and x <= k) for k in (1, 5)})
            row["절 MRR"] = round(mrr(sranks), 3)
        row["질문당_초"] = round((time.time() - t0) / n, 2)
        report.append(row)
    r.close()

    base_name = configs[0][0]
    for row in report:
        row["MRR 차이(기존 대비, 95%구간)"] = paired_ci(note_ranks[base_name], note_ranks[row["설정"]])
        if sec_ranks[row["설정"]]:
            row["절 MRR 차이(기존 대비, 95%구간)"] = paired_ci(sec_ranks[base_name], sec_ranks[row["설정"]])

    n = len(qs)
    print(f"질문 {n}개 (절 정답 {len(sec_qs)}개), 1차 후보 {a.fetch_k}개, 장치 {r.device}\n")
    cols = list(report[0])
    print("| " + " | ".join(cols) + " |\n|" + "|".join(":--" if c == "설정" else "--:" for c in cols) + "|")
    for row in report:
        print("| " + " | ".join(f"{row[c]}/{n}" if c.startswith("적중") else
                                f"{row[c]}/{len(sec_qs)}" if c.startswith("절@") else str(row[c]) for c in cols) + " |")
    Path(a.out).write_text(json.dumps({"questions": n, "fetch_k": a.fetch_k, "summary": report, "detail": detail},
                                      ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
