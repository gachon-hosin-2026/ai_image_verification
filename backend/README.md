# AI 이미지 진위 판별 — 백엔드 서버

점수 방향: **높을수록 실사, 낮을수록 AI 생성** (0–100).
`USE_MOCK_PIPELINE=true` 면 점수와 등급만 시험용 값(기본 38점)이고, EXIF, C2PA, FFT, ELA 는 실제로 계산합니다.
딥러닝(Stage 3)은 `MOCK_STAGE3=true` 이고 모델 파일이 있을 때만 실제로 돌며, 이때도 점수는 시험용 값입니다.

## 팀 역할별 작업 위치

| 담당 | 수정할 곳 | 건드리지 말 것 |
|---|---|---|
| AI / 포렌식 | `app/pipeline/` (stage0~5, `ela_ghost.py`, `ela_dq.py`, `orchestrator.py`), `models/` | `app/api`, `app/main.py`, `app/schemas` |
| 백엔드 | `app/api`, `app/core`, `app/db`, `app/main.py` | — |
| 프론트엔드 | (코드 수정 없음) `/docs` 의 계약대로 호출 | — |

Stage 0~5 는 모두 구현되어 있습니다. `USE_MOCK_PIPELINE=false` 로 바꾸고 `models/detector.onnx` 를 넣으면 실제 판별로 동작합니다.
처음부터 따라 하는 방법은 [docs/local-guide.md](../docs/local-guide.md) 에 있습니다.

---

## 실행 방법

**가장 쉬운 방법:** 저장소 루트의 `scripts\start-dev.bat` 더블클릭 (개인 개발 서버: 백엔드 8001 + 프론트 3001).
공용 서버 운영은 [docs/server-guide.md](../docs/server-guide.md) 를 보세요.

아래는 스크립트 없이 직접 실행하는 방법입니다.

> 권장 Python: **3.11 ~ 3.14** (Dockerfile 은 3.11)

### 1) 최초 1회 설치

**Windows (cmd)**
```cmd
cd backend
py -3 -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
copy .env.example .env
```

**macOS (터미널)**
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 2) 접근 키 설정 (최초 1회)

외부에 공개하기 전에 `.env` 의 `ACCESS_KEY` 를 반드시 채우세요. 키는 아래 명령으로 만들 수 있습니다.
```cmd
python -c "import secrets; print(secrets.token_urlsafe(24))"
```
출력된 값을 `.env` 에 `ACCESS_KEY=출력된값` 으로 넣고, **팀원에게만 메신저로 따로** 알려주세요. (GitHub 에 올리지 않기)

### 3) 서버 실행 (터미널 ①)

가상환경을 활성화한 상태에서 (Windows / macOS 동일):
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
- `127.0.0.1` 로 켜면 같은 와이파이의 다른 기기는 직접 접속할 수 없고, Tailscale 통로로만 들어옵니다. (학교·카페 와이파이에서 더 안전)
- 확인: http://localhost:8000/health → `{"status":"ok","mode":"mock",...}`
- 시작 로그에 `접근 키 사용 중` 이 보이면 키가 적용된 것입니다.

### 4) Tailscale Funnel 로 고정 공개 주소 열기 (터미널 ②)

> 공용 서버는 `start-server.bat` 가 프론트(3000)를 Funnel 에 연결하고, 프론트가 `/api` 를 백엔드로 전달합니다.
> 아래는 **백엔드만** 직접 공개할 때의 방법입니다.

최초 1회: `winget install --id Tailscale.Tailscale` 설치 → 트레이 아이콘으로 로그인 → 관리 페이지 DNS 에서 MagicDNS·HTTPS 켜기.

```cmd
tailscale funnel 8000
```
- 출력된 `https://pc이름.tailXXXX.ts.net/` 이 **고정 주소**입니다. 다시 켜도 바뀌지 않습니다.
- 공개를 멈추려면 이 창에서 `Ctrl+C`. **테스트할 때만 켜 두세요.**
- 공개 직후 `/.env`, `/wp-config.php` 같은 요청이 로그에 보이는 건 인터넷 전체를 도는 자동 봇입니다. 전부 404 로 막히니 정상입니다.

### 5) 테스트

- `https://고정주소/docs` → 접근 키 입력 → Swagger 화면 오른쪽 위 **Authorize** 에 같은 키 입력 → `POST /api/v1/analyze/image` → **Try it out**
- curl:
```bash
curl -H "X-Access-Key: 접근키" -F "file=@test.jpg" https://고정주소/api/v1/analyze/image
```

> 프론트엔드 참고: `visual_artifacts.*_url` 은 `/static/results/...` 형태의 **상대 경로**입니다.
> 화면에 표시할 때 API 서버 주소를 앞에 붙이세요. 예: `${API_BASE}${gradcam_url}`

---

## 테스트

PR 을 올리면 GitHub Actions 가 자동으로 실행하지만, 올리기 전에 내 컴퓨터에서 먼저 돌려볼 수 있습니다.
```cmd
pip install -r requirements-dev.txt
pytest
```
API 계약(JSON 형식·등급 구간·EXIF 중립), 접근 키, 파일 형식 검사, SSRF 차단, 요청 횟수 제한 등을 확인합니다. (`tests/test_*.py` 20개)

---

## 보안 설정 요약

| 항목 | 내용 |
|---|---|
| 접근 키 | `ACCESS_KEY` 가 있으면 `/api/...` 요청에 `X-Access-Key` 헤더 필요 (없거나 틀리면 401). 첫 화면 예시(`GET /api/v1/showcase`)만 키 없이 열림 |
| `/docs` 보호 | 키가 있을 때만 API 문서·목록(`/openapi.json`) 공개. `/redoc` 은 꺼짐 |
| 요청 횟수 제한 | 같은 IP 의 `POST /api/...` 요청(분석, 피드백, 재압축 테스트)을 합쳐 1분에 `RATE_LIMIT_PER_MIN` 번까지 (초과 시 429 + `Retry-After`). GET 은 제한 없음 |
| 동시 분석 수 | 동시에 4개 분석, 16개 대기까지 (`MAX_CONCURRENT_ANALYSES`, `MAX_QUEUED_ANALYSES`). 넘으면 503 `SERVER_BUSY` + `Retry-After` |
| 보안 헤더 | `nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer` |
| 업로드 검사 | 20MB 제한, 실제 파일 헤더 검사, 초고해상도(압축 폭탄) 차단 |
| URL 분석 | 내부망·사설 IP 차단(SSRF), 리다이렉트마다 재검사 |
| 열려 있는 것 | `/`, `/health`, `/api/v1/showcase`, 결과 이미지(`/static/results/추측 불가능한 UUID 파일명`) |

---

## 첫 화면 예시 사진

- 예시 8장은 `app/showcase_examples/` (사진, 히트맵, `examples.json`)에 들어 있고, 서버가 켜질 때 DB 와 `app/static/results/` 에 자동으로 등록됩니다 (`app/core/showcase_examples.py`). 다시 분석하지 않으므로 모델 파일이 없어도 보입니다.
- 편집 흔적(ELA) 그림은 서버가 켜진 뒤 뒤에서 만듭니다.
- 다른 사진을 보여 주려면 `backend/showcase.json` 에 검사번호 목록(`["검사번호", ...]`)을 넣습니다 (`SHOWCASE_FILE`). 파일이 없으면 기본 8장을 씁니다.

---

## 환경 변수 (`.env`)

| 변수 | 기본값 | 설명 |
|---|---|---|
| `PORT` | 8000 | HF Spaces 에서는 7860 |
| `USE_MOCK_PIPELINE` | true | false 면 실제 stage1~5 + 모델 사용 |
| `MOCK_SCORE_MODE` | fixed | `fixed`=명세 예시 38점 / `hash`=이미지마다 다른 점수(4등급 UI 테스트용) |
| `DATABASE_URL` | (비움 → `backend/app.db`) | PostgreSQL: `postgresql+psycopg://user:pw@host:5432/db` |
| `ALLOW_ORIGINS` | `*` | (쉼표로 여러 개) |
| `CACHE_MATCH` | phash | `phash` / `sha256` / `off` |
| `ACCESS_KEY` | (비움 → 검사 안 함) | 외부 공개 전 필수. 팀원에게만 공유 |
| `RATE_LIMIT_PER_MIN` | 20 | 같은 IP 의 POST /api 요청 분당 최대 (0 = 제한 없음) |
| `MOCK_STAGE3` | false | Mock 모드에서도 딥러닝만 실제로 돌림 (모델 파일 필요, 점수는 계속 Mock) |
| `SCORE_MODE` | dl | `dl` = 딥러닝 + EXIF 가감점 / `meta` = 애매한 구간만 메타 분류기 (분류기 파일이 없거나 맞지 않으면 dl 로 시작) |
| `ONNX_MODEL_FILE` | detector.onnx | `models/` 에서 불러올 딥러닝 모델 파일 |
| `META_CLASSIFIER_FILE` | meta_xgb.joblib | `models/` 에서 불러올 메타 분류기 파일 (`SCORE_MODE=meta` 일 때만) |
| `TRAIN_EXPORT_DIR` | (비움 → 복사 안 함) | 학습에 동의한 업로드 사진, 결과, 피드백을 복사할 폴더 ([server-guide](../docs/server-guide.md) 4절) |
| `SHOWCASE_FILE` | showcase.json | 첫 화면 예시 목록 파일 (없으면 기본 8장) |
| `MAX_CONCURRENT_ANALYSES` | 4 | 동시에 돌리는 분석 수 |
| `MAX_QUEUED_ANALYSES` | 16 | 기다리는 분석 수. 넘으면 503 (0 = 제한 없음) |
| `MAX_UPLOAD_MB` | 20 | 업로드와 URL 이미지의 최대 크기 |
| `URL_FETCH_TIMEOUT_SEC` | 10.0 | URL 분석 때 사진을 받아 오는 제한 시간(초) |

## API 요약

| 메서드 | 경로 | 설명 |
|---|---|---|
| GET | `/`, `/health` | 상태 확인 (`mode`, 단계별 준비 여부 `stages`) |
| POST | `/api/v1/analyze/image` | multipart, 필드명 `file` (JPEG/PNG/WEBP, 20MB 이하). 선택 필드 `train_consent` (분석 기록에 동의 표시만 함. 지금 화면은 피드백에서 받음) |
| POST | `/api/v1/analyze/url` | `{"url": "..."}` — og:image → twitter:image → 첫 `<img>` 순으로 추출 |
| POST | `/api/v1/analyze/recompress-test` | `{"analysis_id": "..."}` — 50% 축소 + JPEG 75 재압축 후 비교 |
| POST | `/api/v1/feedback` | 아래 "피드백 본문" 참고 → 201 |
| GET | `/api/v1/analysis/{analysis_id}` | 검사번호로 저장된 결과 다시 보기 (UUID 형식이 아니면 422, 없으면 404) |
| GET | `/api/v1/showcase` | 첫 화면 예시 목록 (접근 키 없이 열림) |

피드백 본문
- 필수: `analysis_id`, `user_label` = `REAL` / `AI` / `EDITED` / `UNKNOWN` (`CORRECT` 는 예전 값이라 받기만 함)
- 선택: `generator`(`CHATGPT`, `GEMINI`, `OTHER`, `UNKNOWN`), `route`(`camera`, `kakaotalk`, `sns`, `web`, `capture`, `unknown`), `result_check`(`RIGHT`, `WRONG`, `UNSURE`), `train_consent`(true/false), `comment`(2000자 이하)
- 응답: `{"feedback_id", "analysis_id", "status", "saved_for_training"}`. `saved_for_training` 은 사진까지 학습 폴더에 복사됐는지 알려 줌

오류 응답은 모두 `{"error_code": "...", "message": "한국어 설명"}` 형식 (422 만 필드별 상세 `errors` 추가, 429 와 503 `SERVER_BUSY` 는 `Retry-After` 헤더). 코드 목록은 [app/core/errors.py](app/core/errors.py).

| 상태 | error_code |
|---|---|
| 400 | `INVALID_FILE_TYPE` 이미지 아님·손상·빈 파일·해상도 초과 / `UNSAFE_URL` 내부 IP·포트·인증 정보 / `IMAGE_EXTRACT_FAILED` URL 연결·시간 초과·이미지 못 찾음 / `BAD_REQUEST` 본문 파싱 실패 |
| 401 | `UNAUTHORIZED` 접근 키 없음·틀림 |
| 404 | `ANALYSIS_NOT_FOUND` 없는 analysis_id / `NOT_FOUND` 없는 주소 |
| 405 | `METHOD_NOT_ALLOWED` |
| 410 | `ORIGINAL_GONE` 원본 파일 삭제됨 (재압축 테스트) |
| 413 | `FILE_TOO_LARGE` 20MB 초과 (업로드·URL) |
| 422 | `VALIDATION_ERROR` 요청 필드 오류 |
| 429 | `RATE_LIMITED` 요청 너무 많음 |
| 500 | `INTERNAL_ERROR` 서버 내부 오류 (상세 내용은 서버 로그에만) |
| 501 | `NOT_IMPLEMENTED` stage 미구현 |
| 503 | `MODEL_NOT_READY` 실제 모드인데 모델 미로드 / `SERVER_BUSY` 동시 분석 4개 + 대기 16개가 꽉 참 |

예외: 허용 안 된 Origin 의 CORS preflight 거부(400 평문)와 `/docs` 로그인 화면(HTML, 처음엔 200 이고 키가 틀리면 401)은 이 형식이 아님 (브라우저가 처리하는 응답).

---

## 배포

HF Spaces 에 올릴 수 있게 `Dockerfile` 을 만들어 두었지만 배포는 하지 않았습니다.
