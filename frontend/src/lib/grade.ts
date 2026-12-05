// 등급·조작 범위를 화면용 한국어 이름과 색으로 바꾸는 코드
// 1. 백엔드는 영어 Enum 만 보내므로, 사용자에게 보이는 글자는 전부 여기서 정함
import type { Grade, Scope } from "./types";

export const GRADE_INFO: Record<Grade, { label: string; short: string; color: string; range: string }> = {
  SAFE_LIKELY_REAL: { label: "실사 유력", short: "안전", color: "var(--color-safe)", range: "80–100" },
  CAUTION_EDITED_OR_RECOMPRESSED: { label: "편집·재압축 의심", short: "주의", color: "var(--color-caution)", range: "55–79" },
  WARNING_AI_SUSPECTED: { label: "AI 생성 의심", short: "경고", color: "var(--color-warning)", range: "30–54" },
  DANGER_HIGHLY_LIKELY_AI: { label: "AI 생성 매우 유력", short: "위험", color: "var(--color-danger)", range: "0–29" },
};

// 조작 범위 표시 글자·점 색
// 1. 등급 이름("실사 유력" 등)과 겹치지 않는 말을 씀 → 점수 카드 알약 2개가 같은 말을 반복하거나 서로 어긋나 보이지 않음
// 2. 화면에서는 앞에 "조작 범위 ·" 를 붙여 등급 알약과 구분 (ScoreCard). 판정 기준은 백엔드 stage5_report.py 그대로
export const SCOPE_INFO: Record<Scope, { label: string; desc: string; color: string }> = {
  LIKELY_AUTHENTIC: { label: "뚜렷한 흔적 없음", desc: "부분 편집이나 전면 생성 신호가 뚜렷하지 않습니다.", color: "var(--color-faint)" },
  LOCAL_EDIT_SUSPECTED: { label: "부분 편집 의심", desc: "이미지 일부 영역에서만 이상 신호가 모여 있습니다.", color: "var(--color-caution)" },
  GLOBAL_AI_GENERATED: { label: "AI 전면 생성 의심", desc: "이미지 전체에 생성형 AI 특유의 패턴이 퍼져 있습니다.", color: "var(--color-danger)" },
};
