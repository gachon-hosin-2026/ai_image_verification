// 분석 단계 준비 여부를 화면에서 묻는 작은 함수들
// 1. 서버 /health 의 stages 를 보고 판단 → 백엔드(orchestrator.STAGE_READY)만 바꾸면 모든 카드 표시가 같이 바뀜
// 2. stages 가 없는 예전 서버이거나 아직 확인 전이면 "준비됨" 으로 봄 → 예전처럼 전부 보여줌 (가리는 쪽으로 실수하지 않음)
import type { Health, StageKey } from "./types";

// 점수 근거(breakdown) 줄 순서 = 단계 순서
// 1. 백엔드가 항상 [딥러닝, FFT, ELA, EXIF] 순서로 보냄 → i 번째 줄의 단계는 BREAKDOWN_STAGES[i]
export const BREAKDOWN_STAGES: readonly StageKey[] = ["dl", "fft", "ela", "exif"];

// 단계가 준비됐는지
// 1. health·stages·해당 키가 없으면 true → 예전 서버에서도 화면이 그대로 동작
export function stageReady(health: Health | null | undefined, key: StageKey | undefined): boolean {
  if (!key) return true;
  return health?.stages?.[key] ?? true;
}

// Mock 모드인지
// 1. Mock 이면 점수가 가짜라서 화면에 "임시 점수" 로 표시 → 확인 전(null)이면 false
export function isMock(health: Health | null | undefined): boolean {
  return health?.mode === "mock";
}
