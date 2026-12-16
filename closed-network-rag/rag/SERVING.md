# EXAONE 서버 띄우기 · SSH 터널 · Langfuse

전체 구조는 이래요.

```
Mac
 ├─ rag/graph.py (LangGraph 흐름)
 │    ├─ 검색: bge-m3 + BM25 + 리랭커 + Qdrant  ← Mac 안에서
 │    └─ 답하기: http://localhost:8000/v1      ← SSH 터널 → GPU 서버의 vLLM(EXAONE)
 └─ Langfuse: http://localhost:3000           ← Mac의 Docker
```

코드는 늘 `localhost`에만 접속해요. GPU 서버가 런팟이든 사내 서버든 터널만 바꾸면 돼요.

## 1. GPU 서버에서 EXAONE 띄우기 (vLLM)

권장 GPU는 48GB 이상(A6000, L40S, A100)이에요.

```bash
pip install vllm
```

```bash
vllm serve LGAI-EXAONE/EXAONE-4.0-32B-AWQ --served-model-name exaone --host 127.0.0.1 --port 8000 --max-model-len 16384 --gpu-memory-utilization 0.90
```

- `--host 127.0.0.1`: 서버를 인터넷에 열지 않아요. SSH 터널로만 들어올 수 있어요.
- `--served-model-name exaone`: 코드는 모델 이름을 `exaone`으로 불러요. 모델을 바꿔도 코드는 그대로예요.
- 4비트(AWQ) 버전은 약 20GB예요. 런팟 볼륨(`/workspace`)에 받아 두면 다시 켤 때 새로 받지 않아요. `HF_HOME=/workspace/hf`로 지정하세요.
- 다른 버전: `LGAI-EXAONE/EXAONE-3.5-32B-Instruct-AWQ`(오래돼서 설치 문제가 적음), `LGAI-EXAONE/EXAONE-4.0-32B`(원본, 80GB GPU 필요).
- EXAONE 라이선스는 비상업용이에요. 공부용은 괜찮아요.

서버 안에서 확인:

```bash
curl -s localhost:8000/v1/models
```

## 2. Mac에서 SSH 터널 열기

런팟 기준이에요.

1. Mac에 SSH 키가 없으면 만들어요. `ssh-keygen -t ed25519`
2. 공개 키(`~/.ssh/id_ed25519.pub` 내용)를 런팟 Settings > SSH Public Keys에 넣어요.
3. Pod 화면의 Connect > "SSH over exposed TCP"에 나온 IP와 포트로 터널을 열어요.

```bash
ssh -N -L 8000:localhost:8000 root@<IP> -p <포트> -i ~/.ssh/id_ed25519
```

이 터미널은 켜 둔 채로 두세요. 다른 터미널에서 확인:

```bash
curl -s localhost:8000/v1/models
```

`exaone`이 보이면 연결된 거예요.

## 3. Mac에서 Langfuse 띄우기 (Docker)

Langfuse는 PostgreSQL, ClickHouse, Redis, MinIO를 함께 띄워요. Colima에 메모리를 넉넉히 주세요.

```bash
colima start --memory 8 --cpu 4
```

```bash
git clone --depth 1 https://github.com/langfuse/langfuse.git ~/langfuse
```

`~/langfuse/docker-compose.yml`에서 `CHANGEME`로 된 비밀번호들을 바꾸고, `langfuse-web`과 `langfuse-worker`의 환경 변수에 `TELEMETRY_ENABLED: "false"`를 넣어요. 익명 사용 통계를 밖으로 보내지 않게 하는 설정이에요.

```bash
cd ~/langfuse && docker compose up -d
```

1. 브라우저에서 http://localhost:3000 을 열고 계정과 프로젝트를 만들어요.
2. 프로젝트 Settings > API Keys에서 키를 만들어요.
3. Mac 터미널에 키를 환경 변수로 넣어요. 키는 채팅이나 코드에 쓰지 마세요.

```bash
export LANGFUSE_BASE_URL=http://localhost:3000 LANGFUSE_PUBLIC_KEY=pk-lf-... LANGFUSE_SECRET_KEY=sk-lf-...
```

환경 변수가 없으면 추적 없이 그대로 돌아요. LangSmith 추적은 코드에서 항상 꺼 둬요(`rag/tracing.py`).

## 4. 실행

```bash
cd ~/Downloads/study-rag-20261113 && .venv/bin/python -m rag.graph --show-docs "KV 캐시가 왜 메모리를 많이 써?"
```

서버 없이 흐름만 확인:

```bash
cd ~/Downloads/study-rag-20261113 && .venv/bin/python -m rag.test_graph
```

## 5. 폐쇄망에 넣을 때

- **EXAONE, bge-m3, 리랭커 파일:** 인터넷 되는 곳에서 받아 Hugging Face 캐시 폴더째 옮겨요. 검색 코드는 `HF_HUB_OFFLINE=1`로 인터넷 없이 돌아요.
- **파이썬 패키지:** `rag/requirements-rag.txt` 맨 위 설명대로 미리 받아 가요.
- **Langfuse:** Docker 이미지를 `docker save`로 파일로 만들어 옮기고, 안에서 `docker load`해요.
- **SSH 터널 대신:** 사내 GPU 서버와 같은 망이면 `RAG_LLM_BASE_URL`만 그 서버 주소로 바꿔도 돼요.

## 바꿀 수 있는 설정

| 환경 변수 | 기본값 | 뜻 |
|:--|:--|:--|
| `RAG_LLM_BASE_URL` | `http://localhost:8000/v1` | vLLM 서버 주소 |
| `RAG_LLM_MODEL` | `exaone` | vLLM의 `--served-model-name` |
| `RAG_LLM_API_KEY` | `EMPTY` | vLLM에 `--api-key`를 걸었을 때만 |
| `RAG_LLM_MAX_TOKENS` | `1024` | 답 최대 길이 |
| `RAG_LLM_TIMEOUT` | `120` | 요청 하나의 최대 대기 시간(초) |

흐름 설정(검색 횟수, 넘기는 조각 수 등)은 `rag/graph.py` 맨 위에, 지시문은 `rag/prompts.py`에 있어요.
