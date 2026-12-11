// 점수 근거 카드 (신용점수 내역처럼 항목별 가감점 표시)
// 1. 100점에서 시작해 각 분석 항목이 몇 점을 깎았는지(또는 더했는지) 막대로 보여줌
// 2. 0점 항목(예: EXIF 없음)은 '중립'으로 회색 표시. 그래서 EXIF 가 없어도 감점이 아님을 사용자가 알 수 있음
// 3. 준비 안 된 단계(서버 /health 의 stages 가 false)는 회색 + "기능 구현 안됨" 배지, 막대·점수는 숨김 (확인 전이면 "확인 중")
//    → 가짜 값이 실제 근거처럼 보이지 않음
// 4. Mock 모드면 맨 아래를 "임시 점수" 로 표시 → 가짜 점수와 진짜 단계 점수가 섞여 합계가 다를 수 있음을 알림
// 5. 실제 모드(dl 점수 방식, lib/breakdown.ts 의 isDlMode)일 때만 바뀌는 표시
//    → FFT·ELA "참고" 줄: ±0 대신 "참고" 알약, 막대 없음, 문구에 "의심" 이 있으면 주의 색 점 + 주의 색 문구
//    → 딥러닝 줄: 막대 길이·숫자는 가감점, 색은 실사 확률 구간 (문구와 같은 쪽을 가리킴) + "딥러닝 점수 N = 기준 100 −M" 한 줄
//    → 맨 아래에 "100 −7 ±0 ±0 −15 = 78" 식 → 기준 100 + 가감 = 최종 점수 가 눈으로 맞아 보임
//    → "참고" 표시는 FFT·ELA 줄에만 (isReferenceRow). EXIF 줄은 문구가 "(참고, 중립)" 으로 끝나도 점수에 들어가는 일반 줄
// 6. 준비 여부는 결과 기준(resultStageReady) → 예전 Mock 기록을 실제 모드 서버에서 열면 딥러닝 줄은 "기능 구현 안됨"
// 7. 의심 신호 점·계산식은 화면 낭독기용 숨김 글자(sr-only)를 붙임 → 색 점만으로 전달되던 뜻을 소리로도 전달
"use client";

import { motion } from "motion/react";
import { dlTierColor, fmtDelta, hasSignal, isDlMode, isReferenceRow } from "@/lib/breakdown";
import { BREAKDOWN_STAGES, isMock, notReadyLabel, resultStageReady } from "@/lib/stages";
import type { AnalysisResult } from "@/lib/types";
import { useHealth } from "@/lib/useHealth";
import { Card, CardFooter, Stage } from "../ui";

export function BreakdownCard({ result, mock: mockProp }: { result: AnalysisResult; mock?: boolean }) {
  const { health } = useHealth();
  const mock = mockProp ?? isMock(health);
  const dlMode = isDlMode(result.breakdown);
  const maxAbs = Math.max(10, ...result.breakdown.map((b) => Math.abs(b.delta)));

  return (
    <Card>
      <Stage className="items-stretch p-5">
        <div className="flex w-full flex-col justify-center gap-4">
          <div className="flex items-baseline justify-between border-b border-line pb-3 font-mono text-[13px] text-muted">
            <span>기준 점수</span>
            <span className="text-text">100</span>
          </div>
          {result.breakdown.map((b, i) => {
            const ready = resultStageReady(health, BREAKDOWN_STAGES[i], mock);
            const reference = dlMode && isReferenceRow(b, i);
            const signal = reference && hasSignal(b.detail);
            const dlRow = dlMode && BREAKDOWN_STAGES[i] === "dl";
            const neutral = b.delta === 0;
            const color = dlRow
              ? dlTierColor(result.metrics.dl_human_prob)
              : neutral
                ? "var(--color-faint)"
                : b.delta < 0
                  ? "var(--color-danger)"
                  : "var(--color-safe)";
            return (
              <motion.div
                key={b.factor}
                initial={{ opacity: 0, x: -10 }}
                animate={{ opacity: 1, x: 0 }}
                transition={{ delay: 0.15 + i * 0.08 }}
              >
                <div className="flex items-baseline justify-between gap-3">
                  <span className={`flex items-center gap-1.5 text-[14px] font-medium ${ready ? "" : "text-faint"}`}>
                    {ready && signal && <SignalDot />}
                    {b.factor}
                  </span>
                  {!ready ? (
                    <NotReadyBadge label={notReadyLabel(health)} />
                  ) : reference ? (
                    <ReferenceBadge />
                  ) : (
                    <span className="shrink-0 font-mono text-[14px]" style={{ color }}>
                      {fmtDelta(b.delta)}
                    </span>
                  )}
                </div>
                {ready && !reference && (
                  <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-white/[0.05]">
                    <motion.div
                      className="h-full rounded-full"
                      style={{ background: color }}
                      initial={{ width: 0 }}
                      animate={{ width: neutral ? "3%" : `${(Math.abs(b.delta) / maxAbs) * 100}%` }}
                      transition={{ delay: 0.25 + i * 0.08, duration: 0.8, ease: [0.16, 1, 0.3, 1] }}
                    />
                  </div>
                )}
                <p className={`mt-1.5 text-xs ${!ready ? "text-faint" : signal ? "text-caution" : "text-muted"}`}>{b.detail}</p>
                {ready && dlRow && (
                  <p className="mt-0.5 font-mono text-[11px] text-faint">
                    딥러닝 점수 {100 + b.delta} = 기준 100 {fmtDelta(b.delta)}
                  </p>
                )}
              </motion.div>
            );
          })}
          <div className="border-t border-line pt-3">
            <div className="flex items-baseline justify-between font-mono text-[13px]">
              <span className="text-muted">{mock ? "임시 점수" : "최종 점수"}</span>
              <span className="text-[15px] text-text">{result.authenticity_score}</span>
            </div>
            {dlMode && <SumLine result={result} />}
            {mock && <p className="mt-1 text-[11px] text-faint">AI 모델 연결 전이라 합계와 다를 수 있음</p>}
          </div>
        </div>
      </Stage>
      <CardFooter title="점수 계산" sub={dlMode ? "딥러닝 점수 + EXIF 가감 · FFT·ELA 는 참고" : "항목별 가감점 내역"} />
    </Card>
  );
}

// 합계 식 한 줄 ("100 −7 ±0 ±0 −15 = 78")
// 1. 참고 줄은 회색, 점수에 들어간 줄은 밝게 → 어느 항목이 점수를 움직였는지 한눈에 보임
// 2. 좁은 화면(360px)에서는 줄바꿈 허용 (flex-wrap)
function SumLine({ result }: { result: AnalysisResult }) {
  return (
    <p className="mt-1 flex flex-wrap justify-end gap-x-1.5 font-mono text-[11px] text-faint">
      <span className="sr-only">점수 계산식:</span>
      <span className="text-muted">100</span>
      {result.breakdown.map((b, i) => (
        <span key={b.factor} className={isReferenceRow(b, i) ? "text-faint" : "text-muted"}>
          {fmtDelta(b.delta)}
        </span>
      ))}
      <span className="text-muted">= {result.authenticity_score}</span>
    </p>
  );
}

// 의심 신호 점 (참고 줄 문구에 "의심" 이 있을 때)
// 1. 점은 낭독기에서 숨기고(aria-hidden) 숨김 글자 "의심 신호" 를 대신 읽힘 → RecompressCard 도 같이 씀
export function SignalDot() {
  return (
    <>
      <span className="size-1.5 shrink-0 rounded-full bg-caution" aria-hidden="true" />
      <span className="sr-only">의심 신호:</span>
    </>
  );
}

// "참고" 작은 알약 (점수에 안 더한 줄)
// 1. ±0 자리에 대신 표시 → 0점이 '특이점 없음' 이 아니라 '점수에 안 넣음' 임을 구분
function ReferenceBadge() {
  return <span className="shrink-0 rounded-full border border-line px-2 py-0.5 text-[11px] text-muted">참고</span>;
}

// "기능 구현 안됨" / "확인 중" 작은 배지
// 1. 점수 자리에 대신 표시 → 0점이 '중립 판정' 인지 '아직 없음' 인지 헷갈리지 않음
// 2. 글자는 notReadyLabel 이 정함 → 서버 상태 확인 전이면 "확인 중"
function NotReadyBadge({ label }: { label: string }) {
  return <span className="shrink-0 rounded-full border border-line px-2 py-0.5 text-[11px] text-faint">{label}</span>;
}
