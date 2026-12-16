# 폐쇄망용 수업 노트 RAG: LangGraph 흐름 개선과 Langfuse 평가

AI 과정 수업 노트 70개를 검색해서 답하는 RAG이다. 이 프로젝트에서 한 일은 두 가지다.

1. **LangGraph 흐름을 다시 짰다.** 질문의 답변이 나오기까지 오래 걸릴 수 있는 구조를, 질문의 난이도에 따라 세 갈래로 나누는 구조로 바꿨다.
2. **폐쇄망처럼 평가했다.** 인터넷을 차단한 Colab GPU에서 EXAONE을 돌려 이전 흐름(`graph.py`)과 새 흐름(`graph_fast.py`)을 같은 질문으로 평가하고, 결과를 로컬 Langfuse에서 나란히 비교했다.

> 가장 중요하게 본 것은 **첫 글자가 빨리 나오는 것(TTFT)** 과 **정확도**이다.

![확인 화면 시연: 질문하면 답이 나오고, 갈림길·첫 글자 시간·출처·진행 과정이 함께 보인다](docs/images/demo.gif)

*인터넷을 차단한 Colab GPU(A100)에서 띄운 FastAPI 확인 화면이다(2배속). 고화질 영상: [docs/images/demo.mp4](docs/images/demo.mp4)*

## 결과 요약

질문 136개를 두 흐름으로 같은 모델·같은 GPU(Colab A100, 외부 접속 차단 0건)에서 돌렸다. 아래 숫자는 **처음 보는 시험용 91개**의 결과다([평가 설계](#평가-설계-조정용-45개와-시험용-91개)). 차이 옆의 괄호는 짝지은 부트스트랩 95% 구간이고, 구간에 0이 들어가면 "차이 없음"으로 읽는다.

| 지표 | 이전 (`graph.py`) | 이후 (`graph_fast.py`) | 차이 (이후 − 이전) |
|---|--:|--:|:--|
| **첫 글자 시간 평균** | 1.18초 | **0.84초** | **−0.34초** [−0.43, −0.24] · 29% 빨라짐 |
| 첫 글자 시간 p90 | 1.51초 | 1.50초 | 같음 |
| 질문당 전체 시간 | 2.68초 | 2.71초 | 차이 없음 |
| **EXAONE 호출 수** | 4.0 | **2.65** | **−1.35** [−1.52, −1.17] |
| 정답 노트 MRR | 0.875 | 0.854 | 차이 없음 (−0.02 [−0.07, +0.02]) |
| 정답 노트 인용률 | 0.868 | 0.868 | 같음 |
| **답 요점 반영률 (Judge)** | 0.454 | 0.466 | 차이 없음 (+0.01 [−0.05, +0.07]) |
| 노트와 어긋나는 답 (Judge) | 6.6% | 8.8% | 차이 없음 (+2.2%p [−3.3, +7.7]) |
| 두 답 직접 비교 (Judge) | 20승 | 19승 | 같음 52개 · 차이 없음 |

**한 줄로:** 이후 흐름은 **답이 시작되는 시간을 0.34초(29%) 줄이고 EXAONE 호출을 3분의 1 줄였는데, 검색 정확도와 답 내용은 통계적으로 차이가 없었다.**

빠른 흐름에서 질문이 어느 길로 갔는지 보면 이유가 보인다(시험용 91개).

| 갈림길 | 질문 수 | 첫 글자 시간 | 정답 노트 MRR |
|---|--:|--:|--:|
| direct (바로 답하기) | 50 (55%) | **0.47초** | **0.967** |
| multi (개념 나누기) | 17 | 1.25초 | 0.675 |
| rewrite (질문 바꾸기) | 24 | 1.33초 | 0.747 |

**읽는 법:** 질문의 절반 이상이 direct로 가서 0.5초 안에 답이 시작됐고, 정확도도 거의 그대로였다. 평균이 빨라진 이유가 이것이다. 반대로 multi와 rewrite로 간 질문은 정확도가 낮았다. 특히 rewrite는 "다시 찾기"용 지시문 때문에 노트와 먼 검색어를 만드는 문제가 있다([docs/EVALUATION.md](docs/EVALUATION.md) 5절).

**답이 짧다:** 요점 반영률이 두 흐름 모두 0.46 정도로 낮다. 답 평균 길이가 120~140자라서, "Few-shot 방식이에요"처럼 질문에 나온 개념 이름만 말하고 설명을 빼는 답이 많았다. 흐름보다 답하기 지시문을 고쳐야 할 부분이다.

조정용 45개의 결과(첫 글자 1.32초 → 0.89초 등)도 같은 방향이었다. 세트별·묶음별 숫자는 [docs/EVALUATION.md](docs/EVALUATION.md)에 있다.

## 평가 설계: 조정용 45개와 시험용 91개

평가 질문 136개를 두 묶음으로 나눠서 본다.

| 묶음 | 질문 | 이유 |
|---|---|---|
| 조정용 (dev) | 세트마다 앞 15개, 모두 45개 | 갈림길 기준값(0.5)을 정할 때 결과를 이미 본 질문이다 |
| 시험용 (test) | 나머지 91개 | 기준값을 정한 뒤 처음 보는 질문이다 |

**나눈 근거:** 갈림길 기준값은 위 결과 요약의 45개를 보고 정했다. 그 45개는 기준값이 잘 맞게 고른 셈이라, 같은 질문으로 다시 재면 점수가 좋게 나오기 쉽다. 시험 문제를 미리 보고 공부한 것과 같다. 그래서 **대표 숫자는 시험용 91개로 낸다.** 조정용 45개의 점수는 따로 적어서, 두 묶음의 차이로 기준값이 얼마나 과하게 맞춰졌는지 본다.

## 답 내용 채점: LLM Judge

검색 점수만으로는 답이 맞는지 알 수 없다. 그래서 EXAONE이 쓴 답을 다른 모델이 노트 기준으로 채점한다(`rag/judge.py`).

| 항목 | 정한 것 | 이유 |
|---|---|---|
| Judge 모델 | Qwen3.8-27B 4비트 (AWQ) | 자기 답을 자기가 채점하면 후해지기 쉬워서 EXAONE과 다른 계열을 쓴다. A100 40GB 한 장에서 돌고, Apache 2.0이다 |
| 채점 기준 | 질문마다 핵심 요점 2~4개 | Judge가 자기 지식으로 판단하지 않고, 노트 정답 절에서 뽑은 요점이 답에 있는지만 본다 |
| 채점표 공유 | 다르게 말한 질문은 원래 질문의 채점표를 쓴다 | 같은 질문을 바꿔 쓴 것이라 답에 들어갈 내용이 같다. 채점표는 78개다 |
| 채점표 검토 | 시험용 질문의 채점표 48개를 **Claude Opus**가 노트와 대조해 검토 (6개 수정) | 대표 숫자가 나오는 묶음이라서다. 조정용 채점표는 초안 그대로 두고 따로 표시한다 |
| Judge 검사 | 시험용 답 40개를 **Claude Opus**가 따로 채점해 Qwen과 비교 | 어느 흐름의 답인지, Qwen이 어떻게 판정했는지는 보지 않고 채점했다. 40개면 일치율의 95% 구간이 약 71~93%다 |

점수는 세 가지다.

- `answer_coverage`: 요점을 답에 담은 비율 (있음 1, 일부 0.5, 없음 0의 평균)
- `answer_wrong`: 노트와 어긋나는 내용이 있음 (1/0)
- `answer_links`: 여러 개념 질문에서 개념 사이의 관계를 설명함 (1/0)

이전/이후 흐름은 같은 질문의 두 답을 나란히 보여 주고 더 나은 쪽을 고르게 한다. Judge는 먼저 보이는 답을 고르는 경향이 있으므로 순서를 바꿔 두 번 묻고, 두 번 다 같은 쪽을 고를 때만 승리로 친다. 두 흐름의 차이는 시험용 91개에서 부트스트랩 95% 구간으로 보고, 구간에 0이 들어가면 "차이 없음"으로 적는다. 방법은 [docs/EVALUATION.md](docs/EVALUATION.md)에 자세히 적었다.

### Judge를 믿을 수 있는가

시험용 답 40개(base 20, fast 20)를 Claude Opus가 따로 채점해 Qwen 판정과 비교했다. 세 기준을 모두 통과했다.

| 확인 | 결과 | 기준 |
|---|--:|--:|
| 틀린 내용 판정 일치 | **98%** (39/40, 95% 구간 87~100%) | 85% 이상 |
| 요점 반영률 차이 평균 | **0.10** | 0.15 이하 |
| 요점 판정이 정확히 같은 비율 | 80% (95% 구간 71~87%) | — |
| 순서를 바꿔 물어도 같은 판정 (두 답 비교) | **86%** | 80% 이상 |

두 채점자가 정반대(있음 ↔ 없음)로 본 요점은 하나도 없었다. 어긋난 곳은 대부분 Claude Opus가 "일부"로 본 요점을 Qwen이 "없음"으로 본 경우였다(10개). Qwen이 조금 더 엄격해서, 요점 반영률이 Claude Opus 채점보다 평균 0.05 낮게 나온다. 두 흐름을 같은 Judge로 비교하므로 이 차이는 비교 결과에는 영향을 주지 않는다.

## 전체 구성

```mermaid
flowchart LR
  subgraph MAC["Mac · 운영 구역"]
    direction TB
    NOTE["수업 노트 70개<br/>조각 2,254개"] --> IDX[("Qdrant 벡터 + BM25")]
    ZIP["반입 zip<br/>코드 · 인덱스"]
    CHK["반출 검사<br/>SHA-256 대조"]
    LF[("Langfuse<br/>self-hosted · 127.0.0.1")]
    API["FastAPI 확인 화면"]
  end
  subgraph GPU["Colab A100 · GPU 구역 (외부 접속 차단)"]
    direction TB
    WH["wheel만으로 설치<br/>pip --no-index"] --> GUARD["socket 가드<br/>127.0.0.1만 허용"]
    GUARD --> VLLM["vLLM 0.35<br/>EXAONE-4.0-32B-AWQ"]
    VLLM --> EVAL["eval_offline.py<br/>base · fast 평가"]
  end
  ZIP -- "반입" --> WH
  EVAL -- "반출 zip" --> CHK --> LF
  IDX -.-> API
```

| 역할 | 사용한 것 |
|---|---|
| 답하기 모델 | EXAONE-4.0-32B-AWQ (4비트, 약 17GB), vLLM OpenAI 호환 서버, `temperature=0` |
| 의미 검색 | BAAI/bge-m3 (1,024차원), Qdrant 로컬 모드 |
| 키워드 검색 | BM25 + kiwipiepy 형태소 분석 |
| 순위 합치기 · 다시 줄 세우기 | RRF(k=60) → bge-reranker-v2-m3 (상위 10개, fp16) |
| 흐름 | LangGraph `StateGraph` |
| 평가 기록 · 비교 | Langfuse (self-hosted, Python SDK v5) |
| 확인 화면 | FastAPI + SSE 스트리밍 |

## LangGraph 흐름: 이전과 이후

보라색은 EXAONE을 부르는 단계, 초록색은 검색만 하는 단계, 회색은 규칙으로만 판단하는 단계다.

### 이전: 모든 질문이 같은 길 (`rag/graph.py`)

```mermaid
flowchart TD
  Q([질문]) --> RW["rewrite<br/>노트식 검색어 2개 만들기"]
  RW --> RT["retrieve<br/>검색어마다 하이브리드 검색 → RRF → 리랭커"]
  RT --> GR["grade<br/>질문에 맞는 조각 고르기"]
  GR -- "없음 (검색 2번까지)" --> RW
  GR -- "있음" --> GE["generate<br/>출처 붙여 답하기"]
  GE -- "맞는 조각 없음" --> END1([끝])
  GE --> CK["check<br/>답이 조각에 근거했나"]
  CK -- "근거 부족 (답 2번까지)" --> GE
  CK -- "통과" --> END1

  classDef llm fill:#EEEDFE,stroke:#534AB7,color:#3C3489
  classDef search fill:#E1F5EE,stroke:#0F6E56,color:#085041
  class RW,GR,GE,CK llm
  class RT search
```

답의 첫 글자가 나오기 전에 EXAONE을 **두 번**(rewrite, grade) 불러야 했다. 게다가 rewrite는 검색을 좋게 하지 못했다. 같은 45개에서 질문을 그대로 검색한 MRR은 0.900인데, rewrite를 거친 이전 흐름은 0.883이었다. 시간을 쓰고도 검색은 조금 나빠진 셈이다.

### 이후: 질문에 따라 세 갈래 (`rag/graph_fast.py`)

```mermaid
flowchart TD
  Q([질문]) --> FI["first<br/>질문 그대로 하이브리드 + 리랭커"]
  FI --> RO{"route<br/>LLM 없이 판단"}
  RO -- "multi<br/>연결 표현 + 노트 2개 이상" --> DE["decompose<br/>개념별 검색어 최대 3개"]
  RO -- "direct<br/>1위 점수 ≥ 0.5" --> GE
  RO -- "rewrite<br/>그 밖" --> RW["rewrite"]
  DE -- "개념 2개 이상" --> RM["retrieve_multi<br/>개념당 3조각 · 번갈아 담기"]
  DE -- "개념 1개 (multi_one)" --> GE
  RM --> GE
  RW --> RT["retrieve"] --> GR["grade"]
  GR -- "없음 (검색 2번까지)" --> RW
  GR -- "있음" --> GE["generate<br/>스트리밍 · 첫 글자 시간이 여기서 정해짐"]
  GE -- "맞는 조각 없음" --> END2([끝])
  GE --> CK["check<br/>결과만 표시 · 답을 다시 쓰지 않음"]
  CK --> END2

  classDef llm fill:#EEEDFE,stroke:#534AB7,color:#3C3489
  classDef search fill:#E1F5EE,stroke:#0F6E56,color:#085041
  classDef rule fill:#EFEFEF,stroke:#5E5E5E,color:#444444
  class DE,RW,GR,GE,CK llm
  class FI,RM,RT search
  class RO rule
```

바뀐 점은 네 가지다.

| | 이전 | 이후 |
|---|---|---|
| 첫 검색 | EXAONE이 만든 검색어로 검색 | **질문 그대로** 먼저 검색 (LLM 없음) |
| 길 고르기 | 없음 (한 길뿐) | 리랭커 1위 점수와 질문 표현으로 세 갈래 |
| 여러 개념 질문 | 한 번에 검색해서 한 개념이 자리를 다 차지함 | 개념마다 따로 검색해 **번갈아 담음** |
| 근거 확인 실패 | 답을 다시 씀 (화면의 답이 바뀜) | 표시만 함 (스트리밍한 답을 유지) |

경로별로 답하기 전에 부르는 EXAONE 횟수는 direct 0번, multi 1번, rewrite 2번이다. 이전에는 모든 질문이 2번이었다. 노드와 상태(State)의 자세한 설명은 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)에 있다.

## 폐쇄망처럼 돌리기

최종 목표는 인터넷이 없는 폐쇄망에서 돌리는 것이다. 실행 중에 몰래 인터넷을 쓰는 코드가 있으면 폐쇄망에서 멈추기 때문에, Colab에서 미리 인터넷을 막고 돌려 봤다.

- **설치:** 미리 받아 둔 wheel 파일로만 설치했다 (`pip install --no-index --find-links`).
- **모델:** 미리 받아 둔 파일만 읽게 했다 (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`).
- **통계 전송 끄기:** `VLLM_NO_USAGE_STATS=1`, `DO_NOT_TRACK=1`, Langfuse `TELEMETRY_ENABLED=false`.
- **외부 접속 차단:** `sitecustomize.py`로 파이썬의 모든 소켓 연결을 가로채서 127.0.0.1만 허용하고, 막을 때마다 기록했다. **평가 중 차단 기록 0건**이었다.
- **반입 · 반출:** 결과는 zip 파일로만 나오고, Mac에서 SHA-256을 대조한 뒤 Langfuse에 올렸다. Colab은 Langfuse에 직접 연결하지 않는다.

방법은 [docs/OFFLINE.md](docs/OFFLINE.md)에 정리했다.

## 저장소 구성

```
.
├── rag/
│   ├── graph.py              # 이전 흐름
│   ├── graph_fast.py         # 이후 흐름
│   ├── retrieval.py          # bge-m3 + BM25 + RRF + 리랭커
│   ├── prompts.py, llm.py    # 지시문, EXAONE 연결
│   ├── eval_offline.py       # 폐쇄망 평가 (TTFT·호출 기록, 실행 정보와 SHA-256)
│   ├── scores.py             # 점수 계산 (Colab과 Mac이 같은 코드를 씀)
│   ├── judge.py              # 답 내용 채점 (LLM Judge): 채점표, 채점, 두 흐름 비교, 검사용 채점과 비교
│   ├── eval_keypoints.csv    # 채점표: 질문마다 요점 2~4개 (노트 요약 수준)
│   ├── langfuse_upload.py    # 반출 검사 후 로컬 Langfuse에 올리기
│   ├── streaming.py, api.py  # FastAPI + SSE 확인 화면
│   ├── offline/sitecustomize.py  # 외부 접속 차단
│   └── eval_questions*.json  # 평가 질문 136개 (원래 58 · 다르게 말한 58 · 여러 개념 20)
├── results/exaone4-awq-full/ # 136개 평가와 답 채점 결과 (base, fast, judge_report.md, judge_agreement.json)
├── results/exaone4-awq-p1/   # 첫 평가(45개) 결과
├── colab/                    # Colab 노트북과 반입 패키지 목록
├── data/corpus-verification.json  # 노트·조각 통계 (원문 없음)
└── docs/                     # 구조, 평가, 폐쇄망 방법, 노트 요약, 시연 영상(images/)
```

**포함하지 않은 것:** 노트 원문, 조각 파일(`chunks.jsonl`), 벡터 인덱스. 벡터 DB에도 조각 원문이 함께 저장되기 때문에 셋 다 뺐다. 노트가 다루는 내용은 [docs/NOTES.md](docs/NOTES.md)에 요약했다. 인덱스를 만드는 전처리·임베딩 코드도 이 저장소에는 없다. 같은 형식(`manifest.json`이 가리키는 `chunks.jsonl`과 Qdrant 폴더)으로 자기 자료를 넣으면 나머지 코드는 그대로 돌아간다.

## 실행

```bash
pip install -r requirements.txt -r rag/requirements-rag.txt

# 검색만 (EXAONE 없이도 됨)
python -c "from rag.retrieval import Retriever; [print(h['score'], h['title'], h['heading']) for h in Retriever().search('KV 캐시가 왜 메모리를 많이 써?', top_k=5)]"

# 답하기 (EXAONE 서버가 localhost:8000에 있어야 함, rag/SERVING.md)
python -m rag.graph_fast "KV 캐시가 왜 메모리를 많이 써?"

# 확인 화면
RAG_FLOW=fast uvicorn rag.api:app --host 127.0.0.1 --port 8001
```

GPU 평가는 `colab/study_rag_offline.ipynb`를 Colab A100에서 위에서부터 실행한다. 노트북에는 설명 셀이 없고, 셀마다 맨 위 주석에 단계 번호가 있다.

| 단계 | 하는 일 |
|---|---|
| 1~6 | 설정, 코드 풀기, 반입 준비(처음 한 번만 인터넷), 오프라인 설치, 외부 접속 차단 |
| 7 | 채점표 초안 (Qwen3.8) |
| 8~12 | EXAONE 서버, 두 흐름 평가 (136개), 비교표 |
| 13 | 확인 화면 (건너뛰어도 됨) |
| 14~16 | EXAONE을 끄고 Qwen3.8로 답 채점, 두 흐름 비교 |
| 17~18 | 결과 zip 반출, 서버 끄기 |

## 한계

- **사람이 검증하지 않았다.** 채점표 검토와 Judge 검사 모두 Claude Opus가 했다. EXAONE(답), Qwen(채점)과 다른 모델이 했다는 점에서 독립적이지만, 사람 채점과의 일치율은 아직 없다.
- Claude Opus 검토와 검사는 폐쇄망 밖(Claude Opus 채팅)에서 한 보조 단계다. 평가 자체(답 생성, Qwen 채점)는 모두 외부 접속을 막은 상태에서 했다.
- 여러 개념 질문의 시험용은 5개뿐이라, 관계 설명 비율(이전 0.2 → 이후 0.8)은 참고만 한다.
- 갈림길 기준값(0.5)은 조정용 45개를 보고 정했다. 다른 노트에서는 다시 맞춰야 한다.
