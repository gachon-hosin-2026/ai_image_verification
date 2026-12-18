# 이거 진짜예요? — 프론트엔드 (Next.js)

AI 이미지 진위 판별 서비스의 웹 화면입니다. 밝은 화면에 남색 머리 줄을 씁니다.

## 실행 방법

**가장 쉬운 방법:** 저장소 루트의 `scripts\start-dev.bat` 더블클릭 → 백엔드·프론트가 같이 켜지고 http://localhost:3001 이 열립니다.

직접 실행하려면 (Node.js 22 권장, 최소 20.9):
```cmd
cd frontend
npm install
npm run dev
```
→ http://localhost:3000. 이 경우 **백엔드가 127.0.0.1:8000 에 켜져 있어야** 분석이 됩니다.

### 백엔드와 연결되는 방식 (프록시)
브라우저는 항상 **같은 주소**(`/api/...`)로 요청하고, Next 서버가 `next.config.ts` 의 프록시로 백엔드에 전달합니다.
그래서 주소가 하나로 통일되고 CORS 설정이 필요 없습니다.

## 접근 키

백엔드에 `ACCESS_KEY` 가 설정돼 있으면, 처음 검사할 때 오류 아래에 **접근 키** 입력칸이 나타납니다. 팀에서 받은 키를 한 번 입력하면 같은 사진으로 자동으로 다시 검사합니다.
- 키는 이 브라우저에만 저장됩니다. 다른 브라우저·기기에서는 다시 입력해야 합니다.
- 키가 틀리면 같은 자리에 입력칸이 다시 나타납니다.
- 키를 코드나 `.env.local` 에 넣지 마세요. 프론트 코드는 누구나 볼 수 있어서 키가 공개됩니다.

## 백엔드 주소 바꾸기

기본은 같은 PC 의 백엔드(`http://127.0.0.1:8000`)입니다. 다른 백엔드에 붙이려면 `frontend\.env.local` 에 한 줄 넣고 다시 실행하세요.
```
BACKEND_URL=https://xodus217.taile57f46.ts.net    # 공용 서버에 붙이기 (프론트만 개발할 때)
```
- `start-dev.bat -UsePublicServer` 를 쓰면 이 설정 없이 자동으로 공용 서버에 붙습니다.
- `npm run build` 할 때의 값이 빌드 결과에 고정되므로, 바꾼 뒤에는 다시 빌드하세요.
- 업로드는 프록시를 거쳐도 최대 20MB 까지 됩니다 (`next.config.ts` 의 `proxyClientMaxBodySize`).

## 파일 구조 (어디를 고치면 되는지)

| 파일 | 하는 일 |
|---|---|
| `src/app/globals.css` | 색·모양 디자인 토큰. **전체 색을 바꾸려면 여기만** |
| `src/app/layout.tsx` | 폰트(Pretendard, Geist Mono), 페이지 제목 |
| `next.config.ts` | 백엔드 프록시 주소·업로드 한도 |
| `src/components/Home.tsx` | 메인 화면. 분석 흐름, 첫 화면 / 검사 기록 / 리포트 전환, 주소창 (`/` · `/?view=history` · `/?id=검사번호`, 뒤로 가기 지원) |
| `src/components/site/Header.tsx` | 남색 머리 줄 (로고, 메뉴, 서버 상태 점, 좁은 화면은 ☰ 메뉴) |
| `src/components/site/UploadPanel.tsx` | 첫 화면 검사 패널 (파일 · 사진 주소 · 검사번호로 찾기, 파일 탭의 입수 경로) |
| `src/components/site/Landing.tsx` | 첫 화면 제목, 4개 검사 엔진, 정확도 숫자, 바닥글 |
| `src/components/site/Showcase.tsx` | 첫 화면 예시 사진 슬라이드 ("이 사진은 안전할까요?"). [자세히 알아보기] 를 누르면 그 사진의 리포트 (#128) |
| `src/components/site/Disclaimer.tsx` | 바닥글 "검사 결과는 참고 정보…" 를 누르면 뜨는 한계와 이용 책임 안내 창 |
| `src/components/report/ReportView.tsx` | 검사 리포트 (점수 게이지, 결론, 탐지 결과 표, 결과 요약, 피드백) |
| `src/components/result/*.tsx` | 리포트 탭 안의 카드 (의심 영역 지도, 점수 계산, 재압축 확인, 세부 수치, 피드백) |
| `src/components/HistoryView.tsx` | 검사 기록 화면 (검사번호로 찾기, 등급별 걸러보기, 기록 카드) |
| `src/components/ui.tsx` | 공통 부품 (리포트 카드 Panel, 의심 영역 지도용 카드·버튼) |
| `src/lib/api.ts` | 백엔드 API 호출 |
| `src/lib/types.ts` | API 응답 타입 (백엔드 스키마와 1:1) |
| `src/lib/grade.ts` | 등급·조작 범위의 한국어 이름과 색 |
| `src/lib/verdict.ts` | 결론 문장, 결과 요약, 탐지 결과 표 (응답을 쉬운 말로) |
| `src/lib/shareCard.ts` | 결과 이미지 카드 (공유용 PNG, 휴대폰은 공유 창 · 컴퓨터는 내려받기) |
| `src/lib/history.ts` | 분석 기록 (브라우저 localStorage) |

이어서 할 일은 코드 안의 `TODO` 주석으로 표시해 두었습니다. (VS Code 검색: `TODO`)

## 운영 배포

지금은 공용 서버(태연 PC)에서 `scripts\start-server.bat` 로 운영 빌드를 실행합니다. 자세한 내용은 [docs/server-guide.md](../docs/server-guide.md).
