# 구조 자세히 보기

이 문서는 질문 하나가 들어와서 답이 나갈 때까지 거치는 단계를 코드 기준으로 설명한다.

- 검색기: `rag/retrieval.py`
- 이전 흐름: `rag/graph.py`
- 이후 흐름: `rag/graph_fast.py`
- 스트리밍과 화면: `rag/streaming.py`, `rag/api.py`

## 1. 검색기: 하이브리드 검색 + 리랭커

모든 흐름이 같은 검색기를 쓴다. LLM은 쓰지 않는다.

```mermaid
flowchart LR
  Q["질문"] --> D["의미 검색<br/>bge-m3 → Qdrant<br/>코사인 상위 30"]
  Q --> K["키워드 검색<br/>kiwipiepy 형태소 → BM25<br/>상위 30"]
  D --> F["RRF로 합치기<br/>k = 60"]
  K --> F
  F --> R["리랭커<br/>bge-reranker-v2-m3<br/>앞 10개 · fp16 · 512토큰"]
  R --> T["상위 5개 조각<br/>+ 리랭커 점수"]
```

| 설정 | 값 | 이유 |
|---|---|---|
| 1차 후보 수 (`fetch_k`) | 30 | 의미 검색과 키워드 검색 각각 |
| RRF 상수 | 60 | 두 순위를 점수 크기와 관계없이 순위로만 합침 |
| 리랭커 입력 수 (`RERANK_K`) | 10 | 30개 모두 넣던 이전 설정을 줄여 검색 시간을 줄임 |
| 리랭커 정밀도 · 길이 | fp16 · 512토큰 | GPU에서만 fp16 적용 |
| 모델에게 넘기는 조각 수 (`TOP_K`) | 5 | 지시문에는 조각마다 최대 1,200자 |
| 키워드 동의어 | 청킹 → 청크 | 같은 뜻의 다른 표기를 하나로 셈 |

리랭커 점수는 0과 1 사이 값이고, 빠른 흐름은 이 **1위 점수**를 보고 길을 고른다.

## 2. 상태(State): 모든 단계가 같이 보는 메모장

LangGraph에서는 각 단계(노드)가 상태를 읽고, 바꿀 부분만 돌려준다. 돌려준 값은 상태에 합쳐지고, 다음 단계는 합쳐진 상태를 읽는다.

| 필드 | 쓰는 단계 | 뜻 |
|---|---|---|
| `question` | 시작 | 사용자 질문 |
| `queries` | first, rewrite, decompose | 지금까지 써 본 검색어 (원래 질문 포함) |
| `rounds` | first, retrieve, retrieve_multi | 검색 횟수 (최대 2) |
| `docs` | first, retrieve, retrieve_multi | 이번 검색 결과 상위 5개 |
| `relevant` | route, grade, decompose, retrieve_multi | 답하기에 넘길 조각 |
| `answer`, `answers` | generate | 답과 답한 횟수 |
| `grounded`, `check_reason` | check | 근거 확인 결과와 이유 |
| `route` | route, decompose | `direct` · `multi` · `multi_one` · `rewrite` (빠른 흐름만) |
| `first`, `top_score`, `notes_in_top` | first | 1번 검색 결과, 리랭커 1위 점수, 상위 조각이 걸친 노트 수 (빠른 흐름만) |
| `subqueries` | decompose | 개념별 검색어 (빠른 흐름만) |

빠른 흐름의 `FastState`는 이전 흐름의 `State`를 물려받고, 아래 다섯 필드를 더한 것이다.

## 3. 노드

| 노드 | 흐름 | EXAONE | 읽는 것 → 쓰는 것 |
|---|---|:-:|---|
| `first` | 이후 | | question → first, docs, top_score, notes_in_top |
| `route` | 이후 | | question, top_score, notes_in_top → route (direct면 relevant도) |
| `decompose` | 이후 | ✓ | question → subqueries (개념이 하나면 route=multi_one, relevant) |
| `retrieve_multi` | 이후 | | subqueries → docs, relevant |
| `rewrite` | 둘 다 | ✓ | question, queries → queries (검색어 2개 추가) |
| `retrieve` | 둘 다 | | queries → docs, rounds |
| `grade` | 둘 다 | ✓ | docs → relevant (맞는 조각 번호만) |
| `generate` | 둘 다 | ✓ | relevant → answer (출처 번호 포함, 스트리밍) |
| `check` | 둘 다 | ✓ | relevant, answer → grounded, check_reason |

`retrieve`는 검색어마다 하이브리드 검색을 하고, RRF로 합친 뒤 **원래 질문 기준으로** 리랭커를 돌린다. 검색어가 엉뚱하게 바뀌어도 마지막 줄 세우기는 원래 질문을 따른다.

## 4. 갈림길 규칙 (`route`, LLM 없음)

위에서부터 차례로 보고, 처음 맞는 길로 간다.

| 순서 | 조건 | 길 |
|:-:|---|---|
| 1 | 검색 결과가 없음 | rewrite |
| 2 | 질문에 연결 표현이 있고, 상위 5개가 **노트 2개 이상**에 걸침 | multi |
| 3 | 리랭커 1위 점수 ≥ `RAG_FAST_HIGH` (기본 0.5) | direct (점수 0.05 이상 조각만 넘김, 최소 1개) |
| 4 | 그 밖 | rewrite |

연결 표현은 `관계`, `연결`, `비교`, `차이`, `영향`, `함께`, `vs`, `~고,` 같은 말이다(`LINK_RE`). multi를 direct보다 먼저 보는 이유가 있다. 여러 개념을 묻는 질문도 한 개념이 점수가 높으면 direct로 빠져, 나머지 개념의 근거를 놓치기 때문이다.

`decompose`에서 EXAONE이 "하나"라고 답하면(개념이 하나뿐인 질문) `multi_one`으로 기록하고, 1번 검색 결과로 바로 답한다.

`retrieve_multi`는 개념마다 3조각씩 찾은 뒤, 개념 A의 1위, 개념 B의 1위, 개념 A의 2위… 순서로 번갈아 담는다. 한 개념이 다섯 자리를 다 차지하지 않게 하려는 것이다.

## 5. 질문 하나에 EXAONE을 몇 번 부르나

| 길 | 답하기 **전** | 답하기 | 답한 **후** | 합계 |
|---|:-:|:-:|:-:|:-:|
| 이전 흐름 (모든 질문) | 2 (rewrite, grade) | 1 | 1 (+ 다시 쓰기 최대 1) | 4 ~ |
| direct | **0** | 1 | 1 | **2** |
| multi | 1 (decompose) | 1 | 1 | 3 |
| multi_one | 1 (decompose) | 1 | 1 | 3 |
| rewrite | 2 (rewrite, grade) | 1 | 1 | 4 ~ |

첫 글자 시간에 영향을 주는 것은 **답하기 전** 호출이다. 이번 평가의 평균 호출 수는 이전 4.0회, 이후 2.84회였다 (19×2 + 14×3 + 12×4 = 128회 ÷ 45).

```mermaid
sequenceDiagram
  participant U as 사용자
  participant G as LangGraph
  participant S as 검색기
  participant L as EXAONE

  rect rgb(250, 236, 231)
  Note over U,L: 이전 흐름: 첫 글자까지 EXAONE 2번 + 검색 2~3번
  U->>G: 질문
  G->>L: rewrite
  L-->>G: 검색어 2개
  G->>S: 검색어 3개로 검색 · RRF · 리랭커
  S-->>G: 조각 5개
  G->>L: grade
  L-->>G: 맞는 조각 번호
  G->>L: generate
  L-->>U: 첫 글자 (평균 1.38초)
  end

  rect rgb(225, 245, 238)
  Note over U,L: 이후 흐름 direct: 첫 글자까지 검색 1번
  U->>G: 질문
  G->>S: 질문 그대로 검색 · 리랭커
  S-->>G: 조각 5개 + 1위 점수
  G->>G: route (점수 ≥ 0.5)
  G->>L: generate
  L-->>U: 첫 글자 (평균 0.38초)
  end
```

## 6. 근거 확인을 바꾼 이유

이전 흐름은 `check`에서 근거가 부족하면 `generate`로 돌아가 답을 다시 썼다. 그런데 답을 스트리밍하면 사용자는 이미 첫 번째 답을 보고 있다. 그 상태에서 답을 다시 쓰면 화면의 답이 통째로 바뀐다. 그래서 빠른 흐름은 `check` 결과를 표시만 하고 끝낸다. 이번 평가에서는 두 흐름 모두 근거 확인 통과율이 1.0이라, 이 변경으로 잃은 것은 없었다.

## 7. 스트리밍과 기록

- **스트리밍 (`rag/streaming.py`):** 그래프를 스레드에서 돌리고, LangChain 콜백이 알려 주는 노드 이름(`metadata["langgraph_node"]`)을 보고 `generate`의 토큰만 화면으로 보낸다(`on_llm_new_token`). EXAONE 4.0 추론 모드의 `<thought>` 부분은 화면에 보내지 않는다.
- **이벤트 종류:** `step`(단계가 끝남), `token`, `restart`, `error`, `done`.
- **API (`rag/api.py`):**
  - `GET /health`
  - `POST /search`: 검색만
  - `POST /ask`: 한 번에 답
  - `POST /ask/stream`: SSE
  - `GET /`: 확인 화면
- **EXAONE이 없을 때:** 화면은 `/search`로 바꿔 조각 5개만 보여 준다.
- **평가 기록 (`rag/eval_offline.py`):** EXAONE 호출마다 시작, 첫 토큰, 끝 시각과 토큰 수를 기록한다. 첫 글자 시간(TTFT)은 질문을 받은 시각부터 `generate`의 첫 토큰까지다.
- **Langfuse:** 노드 하나가 span 하나, EXAONE 호출 하나가 generation 하나로 남는다. 그래서 틀린 질문을 열면 어느 단계에서 잘못됐는지 바로 보인다.

## 8. 바꿀 수 있는 설정

| 환경 변수 | 기본값 | 뜻 |
|---|---|---|
| `RAG_FLOW` | `fast` | API가 쓸 흐름 (`base` · `fast`) |
| `RAG_FAST_HIGH` | `0.5` | 이 점수 이상이면 direct |
| `RAG_FAST_KEEP` | `0.05` | direct에서 넘길 조각의 최소 점수 |
| `RAG_LLM_BASE_URL` | `http://localhost:8000/v1` | vLLM 주소 |
| `RAG_LLM_MODEL` | `exaone` | vLLM에 등록한 모델 이름 |
| `RAG_LLM_MAX_TOKENS` | `1024` | 답 최대 길이 |
| `HF_HUB_OFFLINE` | `1` | 미리 받은 검색 모델만 사용 |

## 그림을 코드에서 다시 뽑기

README의 그래프 그림은 코드의 `add_edge`와 `add_conditional_edges`를 보고 그렸다. LangGraph는 실제 그래프를 Mermaid로 내보낼 수 있어서, 코드를 바꾼 뒤에는 아래 명령으로 그림이 맞는지 확인할 수 있다.

```python
from rag.graph_fast import FastRAG
# 그래프 모양만 보려는 것이라 검색 모델과 EXAONE은 불러오지 않는다
print(FastRAG(retriever=object(), llm=object()).graph.get_graph().draw_mermaid())
```
