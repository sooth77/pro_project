# 폐쇄망처럼 평가하기

인터넷이 없는 곳에서도 이 RAG가 돌아가는지 미리 확인하는 방법이다. GPU는 Colab에서 빌리고, 실행하는 동안에는 인터넷을 막는다.

```mermaid
flowchart LR
  subgraph OPS["운영 구역 (Mac)"]
    A["1. 반입 zip 만들기"]
    D["4. 반출 검사<br/>SHA-256 대조"]
    E["5. Langfuse에 올리기"]
  end
  subgraph GPU["GPU 구역 (Colab A100)"]
    B["2. 반입 준비<br/>(처음 한 번만 인터넷)<br/>wheel · 모델 파일"]
    C["3. 인터넷 차단 후<br/>설치 → EXAONE<br/>→ 평가 → 반출 zip"]
  end
  A -- "Drive" --> B --> C
  C -- "Drive" --> D --> E
```

**Colab은 Langfuse에 아무것도 보내지 않는다.** 결과는 파일로만 나오고, 운영 구역에서 검사한 뒤 올린다. 망분리 환경에서 GPU 구역과 운영 구역이 나뉘어 있을 때와 같은 방식이다.

## 1. 폐쇄망에서 멈추는 원인과 막은 방법

| 실행 중에 인터넷을 쓰는 곳 | 막은 방법 |
|---|---|
| `pip install`이 PyPI에 접속 | 미리 받은 wheel 파일로만 설치: `pip install --no-index --find-links wheels/` |
| 모델을 불러올 때 Hugging Face에 버전 확인 | `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` |
| vLLM 사용 통계 전송 | `VLLM_NO_USAGE_STATS=1`, `DO_NOT_TRACK=1` |
| vLLM이 자기 IP를 찾으려고 외부 주소에 접속 | `VLLM_HOST_IP=127.0.0.1` |
| Langfuse 서버의 사용 통계 | `TELEMETRY_ENABLED=false`, 포트를 127.0.0.1에만 열기 |
| 그 밖에 모르는 곳 | 아래 외부 접속 차단 |

## 2. 외부 접속 차단: `rag/offline/sitecustomize.py`

파이썬은 시작할 때 `sitecustomize.py`를 자동으로 불러온다. 이 파일은 `OFFLINE_GUARD=1`일 때 `socket.connect`와 `connect_ex`를 바꿔치기한다.

- 127.0.0.1, `::1`, localhost, 유닉스 소켓이면 그대로 연결한다.
- 다른 주소면 연결을 거부하고, `OFFLINE_GUARD_LOG` 파일에 어느 프로그램이 어디로 나가려 했는지 한 줄씩 적는다.
- 이미 다른 `sitecustomize`가 있으면 그것도 이어서 불러온다.

vLLM 서버, 평가, API를 모두 이 상태로 돌렸고, 평가가 끝난 뒤 차단 기록이 **0건**이어야 통과다. 이번 실행은 0건이었다(`run_manifest.json`의 `offline_guard`).

## 3. 실행 순서

### 반입 zip 만들기 (운영 구역)

코드와 함께, 미리 만들어 둔 조각 파일과 인덱스를 묶는다. 이 저장소에는 노트 자료가 없으므로, `manifest.json`이 가리키는 위치에 자기 자료를 둔 뒤 실행한다.

```bash
zip -rq colab/study-rag-colab.zip manifest.json data/prepared indexes rag colab/requirements-colab.txt \
  -x '*.DS_Store' 'rag/runs/*' '*/__pycache__/*' 'indexes/*/qdrant_local/.lock'
```

만든 zip을 Google Drive의 `MyDrive/study-rag/`에 올린다.

### Colab 노트북 (`colab/study_rag_offline.ipynb`)

A100 런타임에서 위부터 실행한다.

노트북에는 설명 셀이 없다. 셀마다 맨 위 주석의 번호(`# 7. 채점표 초안` 등)가 아래 표의 단계 번호다.

| 단계 | 하는 일 | 인터넷 |
|---|---|---|
| 1 | 설정: 실행 이름, 답하는 모델(EXAONE), 채점 모델(Qwen3.8) | — |
| 2 | GPU 확인, Drive 연결, zip 풀기 (Mac zip의 한글 파일 이름 복원) | Drive만 |
| 3 | 반입 준비: wheel과 모델 파일(EXAONE 약 17GB, Qwen3.8 약 21GB, 검색 모델 약 4.5GB)을 `vault/`에 보관 | **처음 한 번만 씀** |
| 4 | wheel로만 설치 (`--no-index`) | 쓰지 않음 |
| 5 | 모델을 세션 디스크로 복사 | 쓰지 않음 |
| 6 | 오프라인 전환, 외부 접속 차단 시험 | 차단 |
| 7 | 채점표 초안: Qwen3.8을 켜서 요점을 쓰고 끈다. CSV를 내려받아 Mac에서 검토 | 차단 |
| 8 | vLLM으로 EXAONE 서버 켜기 | 차단 |
| 9 | 질문 하나로 두 흐름 확인 | 차단 |
| 10 | 작게 먼저 평가 (세트마다 3개) | 차단 |
| 11 | 전체 평가 (136개 × 두 흐름) | 차단 |
| 12 | 두 흐름 비교표, 1위 점수 구간별 적중률 | 차단 |
| 13 | 노트북 안에서 FastAPI 확인 화면 | 차단 |
| 14 | EXAONE과 확인 화면을 끄고 Qwen3.8 켜기 | 차단 |
| 15 | Mac에서 검토한 채점표 올리기 | 차단 |
| 16 | 답 채점, 두 흐름 비교, 보고서, 검사용 채점표 만들기 | 차단 |
| 17 | 결과를 `runs/<실행 이름>.zip` 하나로 묶기 (채점표와 보고서 포함) | 차단 |
| 18 | 서버 끄기 | — |

채점표 검토는 8~13단계가 도는 동안(약 30~40분) Mac에서 하면 기다리는 시간이 줄어든다.

> 모델 파일을 받을 때 Hugging Face의 Xet 저장 방식 때문에 0바이트이거나, 크기만 잡히고 속은 0으로 찬 파일이 생긴 적이 있다. 뒤의 경우는 파일 크기로는 정상처럼 보인다. 노트북 3단계는 `HF_HUB_DISABLE_XET=1`로 받고, 실제 디스크 사용량과 파일 앞부분(safetensors 머리말, torch zip 표시)까지 검사해서 깨진 모델만 다시 받는다. EXAONE-4.0-32B-AWQ는 4개 파일, 합쳐서 약 17GB이다.

### 반출 검사와 Langfuse (운영 구역)

```bash
unzip -o exaone4-awq-p1.zip -d rag/runs/
python -m rag.langfuse_upload --run-dir rag/runs/exaone4-awq-p1/fast --dry-run   # 검사만
python -m rag.langfuse_upload --run-dir rag/runs/exaone4-awq-p1/base
python -m rag.langfuse_upload --run-dir rag/runs/exaone4-awq-p1/fast
```

`langfuse_upload.py`가 지키는 것:

- 결과 파일의 SHA-256이 `run_manifest.json`과 다르면 멈춘다.
- 평가에 쓴 질문 파일이 지금 파일과 다르면 멈춘다.
- Langfuse 주소가 localhost가 아니면 거부한다. `--allow-remote`를 줘야만 올린다.
- 키는 환경 변수(`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`)로만 받는다. 코드와 저장소에는 키가 없다.

## 4. 실제 폐쇄망에 가져갈 때

GPU 서버, 앱, Langfuse가 같은 내부망에 있으면 파일을 옮길 필요가 없다.

- **API:** `RAG_LLM_BASE_URL`을 내부 vLLM 주소로, `LANGFUSE_*`를 내부 Langfuse로 두고 켠다. 질문마다 바로 기록된다.
- **평가:** `python -m rag.eval_offline --flow fast --out-dir …`로 평가하고, 같은 망에서 바로 `rag.langfuse_upload`로 올린다.
- **GPU 구역과 운영 구역이 나뉘어 있으면** 지금 Colab과 똑같이 결과 폴더를 반출하고, `run_manifest.json`의 SHA-256으로 반출 검사를 한다.
