# 내 PC 에서 실행하기

공용 서버 없이 Windows PC 한 대에서 서비스를 켜고, 실제 AI 판별까지 해 보는 방법입니다.
처음 한 번만 준비하면 다음부터는 파일 하나를 더블클릭해서 켭니다.

## 준비물

| 준비물 | 설명 |
|---|---|
| Windows 10 / 11 | 아래 스크립트는 Windows 용입니다 |
| 메모리 8GB 이상 권장 | 판별 모델이 메모리를 1.4GB 정도 씁니다. 그래픽카드는 없어도 됩니다 |
| 디스크 빈 공간 4GB 정도 | 모델 1.2GB + 설치 패키지 1.2GB + 여유 공간 |
| 인터넷 | 처음 설치할 때 필요합니다 |
| **모델 파일 `detector.onnx`** (약 1.2GB) | 용량이 커서 GitHub 에는 없습니다. **[구글 드라이브](https://drive.google.com/file/d/1oCJy5dJjVQbWbILNblo4prZcjJSakXGS/view?usp=sharing)** 에서 받습니다 |

## 처음 한 번만

### 1. 프로그램 설치

시작 메뉴에서 `cmd` 를 열고 아래 세 줄을 한 줄씩 실행합니다. 이미 설치된 것은 건너뛰어도 됩니다.
```cmd
winget install --id Git.Git
winget install Python.Python.3.12
winget install OpenJS.NodeJS.LTS
```
설치가 끝나면 **cmd 창을 닫고 새로 엽니다.** 그래야 방금 설치한 프로그램을 찾습니다.

### 2. 코드 받기

```cmd
cd %USERPROFILE%
git clone https://github.com/gachon-hosin-2026/ai_image_verification.git
cd ai_image_verification
```

### 3. 모델 파일 넣기

[구글 드라이브](https://drive.google.com/file/d/1oCJy5dJjVQbWbILNblo4prZcjJSakXGS/view?usp=sharing) 에서 받은 `detector.onnx` 를 `ai_image_verification\backend\models\` 폴더에 넣습니다. 파일 이름은 바꾸지 않습니다.
아래 명령으로 폴더를 열 수 있습니다.
```cmd
explorer backend\models
```

### 4. 실제 판별 모드로 바꾸기

설정 파일을 만들고 메모장으로 엽니다.
```cmd
copy backend\.env.example backend\.env
notepad backend\.env
```
`USE_MOCK_PIPELINE=true` 를 찾아 `false` 로 바꾸고 저장합니다.
```
USE_MOCK_PIPELINE=false
```
> 이 단계를 빼먹으면 시험용 화면으로 켜져서 **어떤 사진을 넣어도 38점**이 나옵니다.

## 켜기

`scripts\start-dev.bat` 을 더블클릭합니다.

- 처음에는 패키지를 설치하느라 몇 분 걸립니다.
- `DEV-backend`, `DEV-frontend` 창이 새로 열리고, 잠시 뒤 브라우저에 http://localhost:3001 이 열립니다.
- 페이지가 바로 안 나오면 10초쯤 뒤에 새로고침합니다.

**제대로 켜졌는지 확인:** 맨 위 로고 옆 점이 **초록색**("서버 연결됨 · 실제 판별")이고, `DEV-backend` 창에 "모델 로드 완료 (점수 방식: dl)" 줄이 보이면 됩니다.
초록 점은 실제 판별 모드라는 뜻이라, 모델 파일이 없어도 초록색으로 나옵니다.

이제 사진을 끌어다 놓으면 검사 결과가 나옵니다. 접근 키는 필요 없습니다.
올린 사진과 결과는 이 PC 에만 저장되고 공용 서버로 가지 않습니다.

## 끄기

`DEV-backend` 창과 `DEV-frontend` 창을 닫습니다.

## 잘 안 될 때

| 증상 | 해결 |
|---|---|
| 어떤 사진이든 38점이 나옴, 로고 옆 점이 노란색 | 시험용 모드입니다. 4번처럼 `USE_MOCK_PIPELINE=false` 로 바꾸고 껐다 켭니다 |
| 점은 초록인데 검사하면 "AI 모델이 로드되지 않았습니다" 오류 | 모델 파일을 못 찾은 것입니다. `DEV-backend` 창 위쪽에 "모델 로드 실패: 딥러닝 모델 파일이 없습니다" 가 있으면 3번의 파일 위치와 이름(`backend\models\detector.onnx`)을 확인하고 껐다 켭니다 |
| "Python 이 없습니다", "Node.js 가 없습니다", "Git 이 없습니다" | 1번을 다시 하고, 열려 있던 창을 모두 닫은 뒤 다시 실행합니다 |
| "포트 8001(3001) 가 이미 사용 중입니다" | 이미 켜져 있습니다. `DEV-backend`, `DEV-frontend` 창을 닫고 다시 실행합니다 |
| 첫 화면에 "이 사진은 안전할까요?" 예시가 없음 | 백엔드가 켜져 있는지 확인하세요. 예시 8장은 저장소에 들어 있어서 서버를 켜면 자동으로 나옵니다 |
| 사진 주소로 검사가 안 됨 | 로그인이 필요한 사이트는 사진을 가져오지 못합니다. 사진을 저장해서 파일로 올립니다 |
