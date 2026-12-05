// 점수 근거(breakdown) 줄을 화면에서 어떻게 보여줄지 판별하는 작은 함수들
// 1. 백엔드 응답 형식은 그대로 두고, 문구(detail)와 수치만 보고 판단 → BreakdownCard·RecompressCard 가 같이 씀
// 2. 근거: backend/app/pipeline/stage5_report.py — dl 방식은 FFT·ELA 줄 문구 끝에 "(참고, …)" 를 붙이고 delta 0 으로 보냄
//    → 그 문구가 바뀌면 화면은 meta 방식(예전 표시)으로 보일 뿐 깨지지 않음
import type { BreakdownItem } from "./types";

// 문구 끝의 "(참고, …)" 를 찾는 식
// 1. 끝에 있을 때만 → 문구 중간의 괄호(예: "(부분 편집 의심)")는 참고 표시로 보지 않음
const REFERENCE_TAIL = /\(참고, [^)]*\)$/;

// 문구가 "(참고, …)" 로 끝나는 0점 줄인지
// 1. dl 방식의 FFT·ELA 줄이 해당. EXIF 중립 문구도 "(참고, 중립)" 으로 끝날 수 있음
//    → 화면에서 "참고" 알약을 붙일지는 줄 위치까지 보는 isReferenceRow 로 정함
export function isReference(b: BreakdownItem | undefined): boolean {
  return !!b && b.delta === 0 && REFERENCE_TAIL.test(b.detail);
}

// 화면에서 "참고" 로 보여줄 줄인지 (i = 내역서 줄 번호)
// 1. FFT(2번째)·ELA(3번째) 줄만 → 순서는 lib/stages.ts 의 BREAKDOWN_STAGES 와 같음
// 2. EXIF 줄은 문구가 "(참고, 중립)" 으로 끝나도 점수에 들어가는 줄이라 일반 줄(±0)로 보여줌
export function isReferenceRow(b: BreakdownItem | undefined, i: number): boolean {
  return (i === 1 || i === 2) && isReference(b);
}

// dl 점수 방식(실제 모드) 내역서인지
// 1. FFT(2번째)·ELA(3번째) 줄이 둘 다 참고 줄이면 dl 방식 → "기준 100 + 가감 = 최종 점수" 가 맞는 내역서
// 2. Mock·meta 방식은 FFT·ELA 가 자기 점수를 가지므로 false → 예전 표시 그대로
export function isDlMode(breakdown: BreakdownItem[]): boolean {
  return isReference(breakdown[1]) && isReference(breakdown[2]);
}

// 참고 줄 문구 안에 의심 신호가 있는지 ("AI 의심", "부분 편집 의심" 등)
// 1. 있으면 화면에서 주의 색 점 → 점수에 안 들어가도 신호를 놓치지 않게
export function hasSignal(detail: string): boolean {
  return detail.includes("의심");
}

// 딥러닝 실사 확률 → 줄 색
// 1. 구간은 백엔드 stage3_model.py 의 DL_TIERS(0.80 / 0.55 / 0.30)와 같음 → 딥러닝 문구와 색이 항상 같은 쪽을 가리킴
// 2. 80% 이상은 "실사와 일치" 문구라 회색(중립) → 93% 인데 −7 이 빨갛게 보이던 어긋남이 없어짐
export function dlTierColor(p: number): string {
  if (p >= 0.8) return "var(--color-muted)";
  if (p >= 0.55) return "var(--color-caution)";
  if (p >= 0.3) return "var(--color-warning)";
  return "var(--color-danger)";
}

// 가감점 → 글자 ("±0" / "+5" / "−7")
// 1. 음수는 유니코드 빼기 기호(−) → 식 한 줄에서 하이픈보다 또렷함
export function fmtDelta(delta: number): string {
  return delta === 0 ? "±0" : delta > 0 ? `+${delta}` : `−${Math.abs(delta)}`;
}
