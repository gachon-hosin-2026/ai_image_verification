# ai_image_verification: AI 이미지 진위 판별 ("이거 진짜예요?")

업로드한 이미지나 뉴스·커뮤니티 URL 의 이미지가 실제 촬영인지 AI 생성인지 0~100점과 근거로 보여주는 팩트체크 서비스입니다.
점수가 높을수록 실제 촬영, 낮을수록 AI 생성입니다.

가천대학교 AI P-실무프로젝트 호신팀 (2026.11.22 ~ 12.20)

## 한눈에 보기

| 항목 | 내용 |
|---|---|
| 데모 영상 | [구글 드라이브](https://drive.google.com/file/d/1zsD-ynR1FSYsCPuwSPTdtXErmpyvhLPc/view?usp=sharing) |
| 공용 서버 | https://xodus217.taile57f46.ts.net (팀원 PC 에서 운영, 켜져 있을 때만 열림) |
| 직접 켜 보기 | 아래 [교수님 PC 에서 직접 켜기](#교수님-pc-에서-직접-켜기) |
| 판별 방식 | 딥러닝 실사 확률 × 100 + 메타데이터 가감점(카메라 정보 +5, AI 생성 도구 흔적 −15). FFT·ELA 는 근거로만 표시 |
| 딥러닝 모델 | CLIP ViT-L/14 (고정) 중간층 특징 + MLP 판별기, ONNX 로 CPU 추론 (exp023) |
| 학습 데이터 | 115,868장 (공개 데이터셋 + 추가 수집 + 팀 자체 제작) |
| 등급 | 80점 이상 실사 유력 / 55~79 주의 / 30~54 AI 의심 / 30 미만 AI 매우 유력 |
| 주요 기능 | 파일·URL 검사, 의심 영역 지도, AI가 본 곳, 재압축 확인, 검사 기록, 오판 제보(피드백), 첫 화면 예시("이 사진은 안전할까요?") |
| 자동 테스트 | GitHub Actions 백엔드 pytest 696개, 프론트 lint·build |

### 팀

| 이름 | GitHub | 담당 |
|---|---|---|
| 김호선 (팀장) | hosun0720 | 탐지 파이프라인·점수 계산, 메타 분류기, 저장소 규칙, 발표·보고서 |
| 김태연 | xodus217 | 웹·백엔드, 공용 서버 운영, ELA·EXIF |
| 한신별 | hsb020524 | 딥러닝 모델 학습·실험 (ml/) |
| 김도현 | kdhgc | FFT, 데이터 수집, 피드백 기능 |

## 시작하기

### 교수님 PC 에서 직접 켜기
공용 서버가 꺼져 있어도 Windows PC 한 대에서 실제 판별까지 해 볼 수 있습니다. 자세한 설명과 문제 해결은 **[docs/local-guide.md](docs/local-guide.md)** 에 있습니다.

1. **프로그램 설치** (이미 있으면 건너뜀). cmd 에서 한 줄씩 실행한 뒤 cmd 창을 닫고 새로 엽니다.
   ```cmd
   winget install --id Git.Git
   winget install Python.Python.3.12
   winget install OpenJS.NodeJS.LTS
   ```
2. **코드 받기**
   ```cmd
   cd %USERPROFILE%
   git clone https://github.com/gachon-hosin-2026/ai_image_verification.git
   cd ai_image_verification
   ```
3. **모델 파일 받기**: [detector.onnx (구글 드라이브, 약 1.2GB)](https://drive.google.com/file/d/1oCJy5dJjVQbWbILNblo4prZcjJSakXGS/view?usp=sharing) 를 내려받아 `backend\models\` 폴더에 넣습니다. 파일 이름은 바꾸지 않습니다.
4. **실제 판별 모드로 바꾸기**
   ```cmd
   copy backend\.env.example backend\.env
   notepad backend\.env
   ```
   `USE_MOCK_PIPELINE=true` 를 `false` 로 바꾸고 저장합니다. (빼먹으면 어떤 사진이든 38점이 나옵니다)
5. **켜기**: `scripts\start-dev.bat` 을 더블클릭합니다. 가상환경 생성과 패키지 설치를 자동으로 하므로 처음에는 몇 분 걸리고, 끝나면 브라우저에 http://localhost:3001 이 열립니다.
   - 로고 옆 점이 초록색이고 `DEV-backend` 창에 "모델 로드 완료 (점수 방식: dl)" 가 보이면 준비된 것입니다.
   - 내 PC 에서 켠 서버는 접근 키가 필요 없습니다. 올린 사진과 결과는 이 PC 에만 저장됩니다.
6. **끄기**: `DEV-backend`, `DEV-frontend` 창을 닫습니다.

필요한 사양: Windows 10/11, 메모리 8GB 이상 권장(모델이 약 1.4GB 사용), 디스크 여유 4GB, 그래픽카드 불필요.

### 공용 서버에서 써보기
공용 서버 주소로 접속해 사진을 올리면 됩니다 (태연 PC 가 켜져 있을 때만). 처음 한 번은 접근 키 입력칸이 나오니, 팀에서 따로 받은 키를 저장하면 같은 사진을 자동으로 다시 검사합니다.

https://xodus217.taile57f46.ts.net (공용 서버가 켜져 있을 때만 열림)

### 프론트·백엔드 개발 (팀원 모두)
처음 한 번:
```cmd
git clone https://github.com/gachon-hosin-2026/ai_image_verification.git
```
그다음부터는 `scripts\start-dev.bat` 을 더블클릭하면 브라우저에서 http://localhost:3001 이 열립니다.
- 필요한 것: [Git](https://git-scm.com), [Python 3.11+](https://www.python.org), [Node.js 22](https://nodejs.org) (없으면 스크립트가 설치 명령을 알려줌)
- 기본은 시험용(Mock) 모드라 점수가 항상 38점입니다. 실제 판별은 [docs/local-guide.md](docs/local-guide.md) 의 3·4번(모델 파일, `.env`)을 먼저 하면 됩니다.
- 처음 실행할 때 패키지를 자동으로 설치합니다 (몇 분 걸림). 내 PC 에서만 도는 서버라 공용 서버 데이터에는 영향이 없습니다.
- 프론트만 고치면서 공용 서버에 붙이려면 cmd 에서 `scripts\start-dev.bat -UsePublicServer`
- 코드 올리는 방법은 아래 [작업 흐름](#작업-흐름-팀-규칙) 참고

### AI·포렌식 분석 개발
위와 같이 실행한 뒤 `backend/app/pipeline/` 에서 작업합니다.
- Stage 0~5 구현 완료. 실제 모드 점수는 기본 `SCORE_MODE=dl` (딥러닝 실사 확률 × 100 + EXIF 가감점). Stage 2 중 ELA 는 조작 범위(부분 편집 의심) 판정과 근거 표시에 쓰고, FFT 는 수치만 근거로 보여 줌 (판정은 꺼 둠, #71)
  - `SCORE_MODE=meta` + `models/meta_xgb.joblib` 이면 딥러닝 확률이 애매한 사진만 메타 분류기가 FFT·ELA·메타데이터를 함께 보고 점수를 냄. 딥러닝 exp023 에서는 효과가 없어 기본은 dl (ml exp026, 이슈 #108)
- Mock 모드에서도 Stage 1·2 는 실제로 계산함. 딥러닝(Stage 3)까지 실제로 보려면 `backend\.env` 에 `MOCK_STAGE3=true` 를 넣고 `backend\models\detector.onnx` 를 둠
- 실제 모드(`USE_MOCK_PIPELINE=false`)는 `models/detector.onnx` 만 있으면 동작 (`SCORE_MODE=meta` 면 지금 detector.onnx 로 학습한 `models/meta_xgb.joblib` 도 필요, 없으면 dl 로 시작)
- 테스트: `backend` 폴더에서 `.venv\Scripts\python -m pip install -r requirements-dev.txt` (처음 한 번) → `.venv\Scripts\python -m pytest`

### 공용 서버 관리 (태연)
[docs/server-guide.md](docs/server-guide.md) 참고 (시작, 업데이트, 끄기, 접근 키 관리)

## 서버 구성

```
공용 서버 (태연 PC, main 코드만, 학습 데이터가 쌓이는 곳)
  https://xodus217.taile57f46.ts.net
   ├─ /           웹사이트 (Next.js 운영 빌드, 포트 3000)
   └─ /api, /static, /docs, /openapi.json, /health → 같은 PC 의 백엔드로 전달 (FastAPI, 포트 8000)

개인 개발 서버 (각자 PC, feat 브랜치)
  http://localhost:3001 (프론트) → localhost:8001 (백엔드, Mock 모드)
   └─ 고치고 → push → PR → 리뷰 → 병합 → 공용 서버에서 update-server
```

| 스크립트 (`scripts/`) | 누가 | 하는 일 |
|---|---|---|
| `start-dev.bat` | 모두 | 개인 개발 서버 실행 (자동 설치 포함) |
| `start-server.bat` | 공용 서버 관리자 | 공용 서버 + 외부 공개(Funnel) 실행 |
| `update-server.bat` | 공용 서버 관리자 | PR 병합 후 최신 코드로 업데이트·재시작 |
| `stop-server.bat` | 공용 서버 관리자 | 공용 서버 끄기 + 외부 공개 닫기 |

## 저장소 구조

```
ai_image_verification/
├── backend/            # FastAPI 서버 + 분석 엔진 (Python)
│   ├── app/api/        #   API 주소 처리          ← 백엔드 담당
│   ├── app/core/       #   설정·보안              ← 백엔드 담당
│   ├── app/pipeline/   #   Stage 0~5 분석 엔진     ← AI·포렌식 담당
│   └── README.md       #   실행·외부 공개·배포 방법
├── frontend/           # Next.js 웹 화면 (TypeScript)   ← 프론트 담당
│   └── README.md       #   실행 방법·파일 구조
├── ml/                 # 모델 학습·평가 (ml/README.md)
├── infra/              # 서빙 성능 측정·부하 테스트   ← 인프라 담당
├── scripts/            # 더블클릭 실행 스크립트 (개발·공용 서버)
├── docs/               # 내 PC 실행 · 공용 서버 운영 · 시험 사진 수집 안내 + Stage 2 포렌식 측정 결과 · 분석 시간 분석
└── .github/            # 이슈·PR 템플릿, 자동 검사
```

자세한 실행 방법은 각 폴더 README 에 있습니다.
- 백엔드: [backend/README.md](backend/README.md)
- 프론트: [frontend/README.md](frontend/README.md)

## 작업 흐름 (팀 규칙)

이슈 → 브랜치 → 커밋 → PR → 리뷰 → 병합 → 정리 순서로 진행합니다.
누가 언제 무엇을 했는지 기록이 남도록 main 에는 직접 push 하지 않습니다.

### 1. 이슈 만들기
GitHub 의 Issues → New issue 에서 템플릿(기능 / 버그)을 골라 할 일을 적습니다. 이슈 번호(예: `#12`)는 커밋과 PR 에 씁니다.

### 2. 최신 main 받고 브랜치 만들기
```bash
git switch main
git pull
git switch -c feat/backend-access-key
```

### 3. 작게 자주 커밋
```bash
git add backend/app/core/security.py
git commit -m "feat: 접근 키 검사 추가 (#12)"
```
- `git add .` 대신 바꾼 파일을 하나씩 add 합니다. 남의 파일이나 비밀 파일이 같이 올라가는 것을 막기 위함입니다.

### 4. push 하고 PR 만들기
```bash
git push -u origin feat/backend-access-key
```
GitHub 에 뜨는 Compare & pull request 버튼을 누르고, 템플릿 칸을 채운 뒤 본문에 `Closes #12` 를 적습니다.

### 5. 리뷰·승인
다른 팀원 1명 이상이 Files changed 탭에서 코드를 보고 Approve 합니다. 자동 검사(Actions)가 통과했는지도 확인합니다.

### 6. 병합 후 브랜치 삭제
Squash and merge 후 Delete branch. 이슈는 `Closes #12` 로 자동으로 닫힙니다.

### 7. 내 컴퓨터 main 최신화
```bash
git switch main
git pull
git branch -d feat/backend-access-key
```

## 이름 규칙

| 종류 | 형식 | 예시 |
|---|---|---|
| 브랜치 | `종류/영역-내용` | `feat/backend-access-key`, `fix/frontend-upload-error`, `docs/readme-update` |
| 커밋 | `종류: 한 일 (#이슈)` | `feat: 재압축 테스트 카드 추가 (#7)` |

종류: `feat`(기능), `fix`(버그), `docs`(문서), `refactor`(구조 정리), `test`(테스트), `chore`(설정·기타)
영역: `backend`, `frontend`, `pipeline`, `infra`

## 지킬 것

- 비밀 정보: 이 저장소는 Public 입니다. 접근 키·비밀번호는 `.env` 에만 넣고 커밋하지 않습니다.
- 큰 파일: 모델 가중치(`.onnx`, `.joblib`), 학습 이미지, DB 파일은 올리지 않습니다 (`.gitignore` 로 막혀 있음). 사진은 공개에 동의받은 첫 화면 예시 8장(`backend/app/showcase_examples/`)만 예외입니다.
- API 형식 변경: `backend/app/schemas/analysis.py` 를 바꾸면 `frontend/src/lib/types.ts` 도 같은 PR 에서 고칩니다.
- 주석 스타일: 파일·함수 위에 `무엇을 하는 코드` 한 줄 + `1. 어떻게 진행 → 어디에 영향` 번호 목록.
