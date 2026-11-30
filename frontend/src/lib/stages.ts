// 분석 단계 준비 여부를 화면에서 묻는 작은 함수들
// 1. 서버 /health 의 stages 를 보고 판단 → 백엔드(orchestrator.stage_ready)만 바꾸면 모든 카드 표시가 같이 바뀜
// 2. 아직 /health 를 못 받았으면(확인 전·첫 연결 실패) 안전한 쪽으로 가림: 단계는 "준비 안 됨", 점수는 "Mock(임시)"
//    → 가짜 값(Mock 점수·MOCK 히트맵·가짜 실사 확률)이 잠깐이라도 진짜처럼 보이지 않음. 배지 글자는 "확인 중"
// 3. health 는 받았는데 stages 가 없는 예전 서버면 "준비됨" 으로 봄 → 예전 서버에서도 화면이 그대로 동작
import type { Health, StageKey } from "./types";

// 점수 근거(breakdown) 줄 순서 = 단계 순서
// 1. 백엔드가 항상 [딥러닝, FFT, ELA, EXIF] 순서로 보냄 → i 번째 줄의 단계는 BREAKDOWN_STAGES[i]
// 2. 근거: 팀 통합 가이드 3.1 — breakdown 은 항상 4개·이 순서 (고정 계약). 순서가 바뀌면 이 배열도 같이 바꿀 것
export const BREAKDOWN_STAGES: readonly StageKey[] = ["dl", "fft", "ela", "exif"];

// 단계가 준비됐는지
// 1. health 가 없으면(확인 전) false → 가림
// 2. health 는 있는데 stages·해당 키가 없으면 true → 예전 서버
export function stageReady(health: Health | null | undefined, key: StageKey | undefined): boolean {
  if (!key) return true;
  if (!health) return false;
  return health.stages?.[key] ?? true;
}

// Mock 모드인지
// 1. Mock 이면 점수가 가짜라서 화면에 "임시 점수" 로 표시 → 확인 전(null)이면 true (진짜 점수로 오해하지 않게)
export function isMock(health: Health | null | undefined): boolean {
  return !health || health.mode === "mock";
}

// 준비 안 된 단계에 붙이는 글자
// 1. 확인 전이면 "확인 중", 서버가 준비 안 됨이라고 했으면 "기능 구현 안됨" (short 면 "구현 안됨")
export function notReadyLabel(health: Health | null | undefined, short = false): string {
  if (!health) return "확인 중";
  return short ? "구현 안됨" : "기능 구현 안됨";
}
