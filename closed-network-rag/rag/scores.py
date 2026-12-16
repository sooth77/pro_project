"""평가 점수 계산 (한 곳).

Colab(파일 모드)에서도, 폐쇄망(직접 모드)에서도 이 파일 하나로 점수를 낸다.
그래서 어디서 돌렸든 Langfuse에 올라가는 점수의 뜻이 같다.

점수 이름은 Langfuse 화면에서 고르기 쉽게 영어로, 설명(comment)은 한국어로 둔다.
"""
import statistics

SET_NAMES = {"original": "원래 질문", "paraphrase": "다르게 말한 질문", "multi": "여러 개념 연결 질문"}


def rr(rank):
    """순위의 역수. 1위=1, 2위=0.5, 5위 안에 없으면 0."""
    return 1.0 / rank if rank else 0.0


# (이름, 계산, 설명). 값이 None이면 그 점수는 남기지 않는다.
ITEM_SCORES = [
    # 정확도: 검색
    ("note_rr", lambda r: rr(r["graph_note"]), "LangGraph 검색에서 정답 노트 순위의 역수 (1위=1, 5위 밖=0)"),
    ("section_rr", lambda r: rr(r["graph_section"]), "LangGraph 검색에서 정답 절 순위의 역수"),
    ("base_note_rr", lambda r: rr(r["base_note"]), "비교용: 질문 그대로 검색했을 때 정답 노트 순위의 역수"),
    ("required_recall", lambda r: r.get("required_recall"),
     "여러 개념 질문에서 필요한 노트(개념)를 상위 5개 안에 몇 할 찾았나 (전부=1)"),
    ("all_required_found", lambda r: None if r.get("required_recall") is None else float(r["required_recall"] == 1.0),
     "여러 개념 질문에서 필요한 노트를 모두 찾음 (1/0)"),
    ("relevant_has_expected", lambda r: float(r["relevant_has_expected"]), "답에 쓴 조각에 정답 노트가 있음 (1/0)"),
    # 정확도: 답
    ("grounded", lambda r: float(bool(r["grounded"])), "근거 확인 통과: 답이 조각에 근거함 (1/0)"),
    ("cites_expected", lambda r: float(r["cites_expected"]), "정답 노트를 출처로 인용함 (1/0)"),
    ("not_found", lambda r: float(r["not_found"]), "모른다고 답함 (1/0). 정답이 있는 질문이라 낮을수록 좋음"),
    # 속도
    ("ttft_seconds", lambda r: r.get("ttft"), "질문을 받고 답의 첫 글자가 나오기까지 걸린 시간(초)"),
    ("total_seconds", lambda r: r["seconds"], "질문 하나를 끝까지 처리한 시간(초)"),
    ("llm_calls", lambda r: r.get("llm_calls"), "EXAONE을 부른 횟수"),
    ("top_score", lambda r: r.get("top_score"), "빠른 흐름: 질문 그대로 검색했을 때 리랭커 1위 점수(갈림길 기준값 정하기용)"),
    ("retried", lambda r: float(r["rounds"] > 1), "다시 검색함 (1/0)"),
    ("rewrote_answer", lambda r: float(r["answers"] > 1), "답을 다시 씀 (1/0)"),
]


def item_scores(rec):
    out = []
    for name, fn, comment in ITEM_SCORES:
        value = fn(rec)
        if value is not None:
            out.append({"name": name, "value": round(float(value), 4), "comment": comment})
    return out


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.fmean(xs), 4) if xs else None


def _p90(xs):
    xs = sorted(x for x in xs if x is not None)
    return round(xs[min(len(xs) - 1, int(0.9 * len(xs)))], 3) if xs else None


def run_scores(recs):
    """실행 전체 점수. 질문 세트마다 따로, 그리고 전체로."""
    ok = [r for r in recs if "error" not in r]
    groups = {"all": ok, **{s: [r for r in ok if r["set"] == s] for s in SET_NAMES}}
    out = []
    for g, rs in groups.items():
        if not rs:
            continue
        sc = [{s["name"]: s["value"] for s in item_scores(r)} for r in rs]
        col = lambda k: [x.get(k) for x in sc]
        label = "전체" if g == "all" else SET_NAMES[g]
        for name, value, comment in [
            ("note_mrr", _mean(col("note_rr")), "정답 노트 MRR"),
            ("section_mrr", _mean(col("section_rr")), "정답 절 MRR"),
            ("required_recall", _mean(col("required_recall")), "필요한 노트 재현율(여러 개념 질문)"),
            ("all_required_rate", _mean(col("all_required_found")), "필요한 노트를 모두 찾은 비율(여러 개념 질문)"),
            ("grounded_rate", _mean(col("grounded")), "근거 확인 통과 비율"),
            ("cites_expected_rate", _mean(col("cites_expected")), "정답 노트 인용 비율"),
            ("not_found_rate", _mean(col("not_found")), "모른다고 답한 비율"),
            ("ttft_mean", _mean(col("ttft_seconds")), "첫 글자까지 평균 시간(초)"),
            ("ttft_p90", _p90(col("ttft_seconds")), "첫 글자까지 시간의 90번째 백분위(초). 느린 질문 10%의 경계"),
            ("total_mean", _mean(col("total_seconds")), "질문당 평균 처리 시간(초)"),
        ]:
            if value is not None:
                out.append({"name": f"{g}/{name}", "value": value, "comment": f"{label} · {comment} · 질문 {len(rs)}개"})
    for route in sorted({r.get("route") for r in ok if r.get("route")}):
        rs = [r for r in ok if r.get("route") == route]
        sc = [{s["name"]: s["value"] for s in item_scores(r)} for r in rs]
        for name, key, comment in [("count", None, "이 길로 간 질문 수"), ("ttft_mean", "ttft_seconds", "첫 글자까지 평균(초)"),
                                   ("note_mrr", "note_rr", "정답 노트 MRR")]:
            value = float(len(rs)) if key is None else _mean([x.get(key) for x in sc])
            out.append({"name": f"route_{route}/{name}", "value": value, "comment": f"갈림길 {route} · {comment}"})
    errors = len(recs) - len(ok)
    out.append({"name": "all/errors", "value": float(errors), "comment": "오류가 난 질문 수"})
    return out
