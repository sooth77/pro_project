"""학습 노트 검색기: 의미 검색(bge-m3) + 키워드 검색(BM25) + 리랭커(bge-reranker-v2-m3).

API 키 없이 로컬 모델만 쓴다. 모델을 한 번 내려받은 뒤에는 HF_HUB_OFFLINE=1 로 폐쇄망에서 동작한다.

    from rag.retrieval import Retriever
    r = Retriever()
    hits = r.search("KV 캐시가 뭐야?", mode="hybrid", rerank=True, top_k=5)
    hits = r.search("KV 캐시가 뭐야?", mode="hybrid", synonyms=True, group="section", max_per_note=2)

2026-11-15 추가 옵션
- synonyms (기본 켬): 키워드 검색에서 같은 뜻의 다른 표기를 하나로 센다. 지금은 청킹→청크 하나만.
- 리랭커 (기본): 1차 후보 중 앞 10개만, 반정밀도(16비트), 최대 512토큰으로 다시 줄 세운다.
  rerank_k, fp16, max_length로 바꿀 수 있다(이전 설정: 30, False, 1024).
- group="section", max_per_note, weights: 실험용 옵션. 기본은 꺼져 있다(효과가 작아 채택하지 않음).
"""
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RERANKER = "BAAI/bge-reranker-v2-m3"
WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.+#-]*|\d+(?:\.\d+)?")
KEEP_TAGS = ("NN", "VV", "VA", "XR", "SL", "SN", "SH", "MAG")   # 명사·용언 어간·외국어·숫자 등 내용어
SYNONYMS = {"청킹": "청크"}      # 같은 뜻의 다른 표기: 키워드 검색에서 왼쪽 단어를 오른쪽으로 바꿔 센다
RERANK_K = 10                   # 리랭커에 넣는 1차 후보 수
RERANK_MAX_LENGTH = 512         # 리랭커가 읽는 최대 토큰 수(질문+청크)
RERANK_FP16 = True              # 리랭커를 반정밀도(16비트)로 실행. GPU(cuda·mps)에서만 적용
nfc = lambda s: unicodedata.normalize("NFC", s)


def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def section_title(src):
    """청크 출처의 절 제목: 번호로 시작하는 첫 소제목, 없으면 첫 소제목."""
    h = src["headers"]
    levels = [h[k] for k in sorted(h) if k != "h1"]
    for t in levels:
        if re.match(r"\s*\d", t):
            return t
    return levels[0] if levels else h.get("h1", "")


def section_keys(chunk):
    return [(nfc(s["source_path"]), section_title(s)) for s in chunk["sources"]]


class Retriever:
    def __init__(self, device=None, local_only=True):
        self.manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
        self.device = device or pick_device()
        self.local_only = local_only
        path = ROOT / self.manifest["prepared_path"] / "chunks.jsonl"
        self.chunks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        self.pos = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}
        self._embedder = self._kiwi = self._client = None
        self._rerankers = {}
        self._bm25 = {}
        
    # ---------------------------------------------------------------- 의미 검색
    @property
    def client(self):
        if self._client is None:
            from qdrant_client import QdrantClient
            self._client = QdrantClient(path=str(ROOT / self.manifest["index_path"]))
        return self._client

    @property
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(
                self.manifest["embedding_model"], revision=self.manifest["model_revision"],
                device=self.device, local_files_only=self.local_only)
        return self._embedder

    def dense(self, query, n):
        v = self.embedder.encode([query.replace("\n", " ")], normalize_embeddings=True, show_progress_bar=False)[0]
        pts = self.client.query_points(self.manifest["collection"], query=v.tolist(), limit=n).points
        return [(str(p.id), float(p.score)) for p in pts]

    # ---------------------------------------------------------------- 키워드 검색
    @property
    def kiwi(self):
        if self._kiwi is None:
            from kiwipiepy import Kiwi
            self._kiwi = Kiwi()
        return self._kiwi

    @property
    def synonyms(self):
        return SYNONYMS

    def tokenize(self, text, synonyms=False):
        toks = [t.form.lower() for t in self.kiwi.tokenize(text) if t.tag.startswith(KEEP_TAGS)]
        toks += [w.lower() for w in WORD_RE.findall(text)]     # vLLM, top-k, bge-m3 같은 용어는 통째로도 넣는다
        if synonyms:
            syn = self.synonyms
            toks = [syn.get(t, t) for t in toks]
        return toks

    def bm25(self, synonyms=False):
        if synonyms not in self._bm25:
            from rank_bm25 import BM25Okapi
            self._bm25[synonyms] = BM25Okapi([self.tokenize(c["embedding_text"], synonyms) for c in self.chunks])
        return self._bm25[synonyms]

    def keyword(self, query, n, synonyms=False):
        scores = self.bm25(synonyms).get_scores(self.tokenize(query, synonyms))
        order = np.argsort(-scores)[:n]
        return [(self.chunks[i]["chunk_id"], float(scores[i])) for i in order if scores[i] > 0]

    # ---------------------------------------------------------------- 결합·리랭크
    @staticmethod
    def rrf(rankings, k=60, weights=None):
        """순위 기반 결합(Reciprocal Rank Fusion): 점수 척도가 달라도 순위만으로 합친다."""
        weights = weights or [1.0] * len(rankings)
        score = {}
        for w, ranking in zip(weights, rankings):
            for rank, (cid, _) in enumerate(ranking):
                score[cid] = score.get(cid, 0.0) + w / (k + rank + 1)
        return sorted(score.items(), key=lambda x: -x[1])

    def reranker(self, fp16=RERANK_FP16, max_length=RERANK_MAX_LENGTH):
        fp16 = fp16 and self.device in ("cuda", "mps")
        key = (fp16, max_length)
        if key not in self._rerankers:
            import torch
            from sentence_transformers import CrossEncoder
            self._rerankers[key] = CrossEncoder(
                RERANKER, device=self.device, max_length=max_length, local_files_only=self.local_only,
                model_kwargs={"torch_dtype": torch.float16 if fp16 else torch.float32})
        return self._rerankers[key]

    def rerank(self, query, cands, texts=None, rerank_k=RERANK_K, fp16=RERANK_FP16, max_length=RERANK_MAX_LENGTH):
        """1차 후보 중 앞의 rerank_k개만 리랭커로 다시 줄 세운다. 나머지는 원래 순서대로 뒤에 붙인다."""
        head, tail = cands[:rerank_k], cands[rerank_k:]
        texts = texts or {cid: self.by_id[cid]["embedding_text"] for cid, _ in head}
        pairs = [(query, texts[cid]) for cid, _ in head]
        scores = self.reranker(fp16, max_length).predict(pairs, batch_size=16, show_progress_bar=False)
        return sorted(((cid, float(s)) for (cid, _), s in zip(head, scores)), key=lambda x: -x[1]) + tail

    # ---------------------------------------------------------------- 절 단위 묶기
    def window_text(self, cid, max_chars=1500):
        """맞은 청크에 같은 절의 앞뒤 청크를 붙인 문맥(리랭커 입력용)."""
        i, key = self.pos[cid], section_keys(self.by_id[cid])[0]
        parts, lo, hi = [self.by_id[cid]["text"]], i - 1, i + 1
        head = self.by_id[cid]["embedding_text"][: len(self.by_id[cid]["embedding_text"]) - len(self.by_id[cid]["text"])]
        while len("".join(parts)) < max_chars and (lo >= 0 or hi < len(self.chunks)):
            grew = False
            if hi < len(self.chunks) and section_keys(self.chunks[hi])[0] == key:
                parts.append(self.chunks[hi]["text"]); hi += 1; grew = True
            if lo >= 0 and section_keys(self.chunks[lo])[0] == key and len("".join(parts)) < max_chars:
                parts.insert(0, self.chunks[lo]["text"]); lo -= 1; grew = True
            if not grew:
                break
        return (head + "\n".join(parts))[: max_chars + len(head)]

    def group_sections(self, cands):
        """청크 순위를 절 순위로: 각 절은 가장 높은 청크 하나로 대표한다."""
        seen, out = set(), []
        for cid, s in cands:
            key = section_keys(self.by_id[cid])[0]
            if key not in seen:
                seen.add(key)
                out.append((cid, s))
        return out

    @staticmethod
    def cap_per_note(items, by_id, n):
        count, out, rest = Counter(), [], []
        for cid, s in items:
            note = nfc(by_id[cid]["source_path"])
            (out if count[note] < n else rest).append((cid, s))
            count[note] += 1
        return out + rest           # 제한을 넘은 것은 뒤로 미룬다(버리지 않음)

    # ---------------------------------------------------------------- 검색
    def search(self, query, mode="hybrid", rerank=True, top_k=5, fetch_k=30,
               synonyms=True, group=None, max_per_note=None, weights=None,
               rerank_k=RERANK_K, fp16=RERANK_FP16, max_length=RERANK_MAX_LENGTH):
        """mode: dense | keyword | hybrid.  fetch_k: 1차 후보 수.  top_k: 최종 개수."""
        if mode == "dense":
            cands = self.dense(query, fetch_k)
        elif mode == "keyword":
            cands = self.keyword(query, fetch_k, synonyms)
        elif mode == "hybrid":
            cands = self.rrf([self.dense(query, fetch_k), self.keyword(query, fetch_k, synonyms)],
                             weights=weights)[:fetch_k]
        else:
            raise ValueError(mode)
        texts = None
        if group == "section":
            cands = self.group_sections(cands)
            texts = {cid: self.window_text(cid) for cid, _ in cands} if rerank else None
        if rerank and cands:
            cands = self.rerank(query, cands, texts, rerank_k, fp16, max_length)
        if max_per_note:
            cands = self.cap_per_note(cands, self.by_id, max_per_note)
        out = []
        for cid, score in cands[:top_k]:
            c = self.by_id[cid]
            out.append({"chunk_id": cid, "score": score, "title": c["title"], "heading": c["heading"],
                        "source_path": c["source_path"], "sources": [s["source_path"] for s in c["sources"]],
                        "sections": section_keys(c), "text": texts[cid] if texts else c["text"]})
        return out

    def close(self):
        if self._client is not None:
            self._client.close()
            self._client = None
