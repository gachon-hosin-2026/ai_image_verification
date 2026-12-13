// 점수 계산 카드 (세부 정보 탭)
// 1. 실제 모드(dl 점수 방식, lib/breakdown.ts 의 isDlMode): 탐지 결과 표와 같은 식으로 보여줌
//    → 딥러닝 점수(= 실사 확률 × 100) → 촬영 정보·AI 서명 가감 → FFT·ELA 는 "참고" → 맨 아래 "48 −15 = 33"
//    → 예전처럼 "기준 100 −52" 로 보여주지 않음 (탐지 결과 표의 "48" 과 같은 숫자로 맞춤)
//    → 메타 분류기가 점수를 냈으면 FFT·ELA 줄도 보정 점수로 → "48 +5 −3 −6 = 44"
// 2. Mock·meta 방식(FFT·ELA 도 자기 점수가 있음): 기준 100 에서 항목별 가감 → 최종 점수
// 3. 준비 안 된 단계(서버 /health 의 stages 가 false)는 회색 + "기능 구현 안됨" 배지 → 가짜 값이 실제 근거처럼 보이지 않음
//    → 준비 여부는 결과 기준(resultStageReady) → 예전 Mock 기록을 실제 모드 서버에서 열면 딥러닝 줄은 "기능 구현 안됨"
// 4. Mock 이면 맨 아래를 "임시 점수" 로 → 가짜 점수와 진짜 단계 점수가 섞여 합계가 다를 수 있음을 알림
// 5. 참고 줄 문구에 "의심" 이 있으면 주의 색 점 + 화면 낭독기용 숨김 글자 "의심 신호"
"use client";

import { dlTierColor, fmtDelta, hasClassifier, hasSignal, isDlMode, isReferenceRow } from "@/lib/breakdown";
import { BREAKDOWN_STAGES, isMock, notReadyLabel, resultStageReady } from "@/lib/stages";
import type { AnalysisResult } from "@/lib/types";
import { useHealth } from "@/lib/useHealth";
import type { ReactNode } from "react";
import { Panel } from "../ui";

// 내역서 줄 이름 → 화면 이름 (EXIF 줄에는 C2PA 결과도 들어오므로 "촬영 정보 · AI 서명") — RecompressCard 도 같이 씀
export const NAMES: Record<string, string> = { dl: "딥러닝 점수", fft: "FFT 주파수", ela: "ELA 편집 흔적", exif: "촬영 정보 · AI 서명" };

export function BreakdownCard({ result, mock: mockProp }: { result: AnalysisResult; mock?: boolean }) {
  const { health } = useHealth();
  const mock = mockProp ?? isMock(health);
  const dlMode = isDlMode(result.breakdown);
  const order = dlMode ? [0, 3, 1, 2] : [0, 1, 2, 3]; // dl 방식은 점수에 들어가는 줄(딥러닝·EXIF)을 먼저

  return (
    <Panel
      title="점수 계산"
      sub={
        !dlMode
          ? "기준 100점에서 항목별 가감점을 더해요."
          : hasClassifier(result.breakdown)
            ? "딥러닝 점수에 촬영 정보·AI 서명 가감과, FFT·ELA 를 함께 본 보정 점수를 더해요."
            : "딥러닝 점수에 촬영 정보·AI 서명 가감을 더해요. FFT·ELA 는 점수에 넣지 않고 참고만 해요."
      }
    >
      <ul className="flex flex-col divide-y divide-line">
        {!dlMode && <Row name="기준 점수" value="100" />}
        {order.map((i) => {
          const b = result.breakdown[i];
          if (!b) return null;
          const stage = BREAKDOWN_STAGES[i];
          const ready = resultStageReady(health, stage, mock);
          const reference = dlMode && isReferenceRow(b, i);
          const signal = reference && hasSignal(b.detail);
          const dlRow = dlMode && stage === "dl";
          const color = dlRow ? dlTierColor(result.metrics.dl_human_prob) : b.delta < 0 ? "var(--color-danger)" : b.delta > 0 ? "var(--color-safe)" : "var(--color-muted)";
          return (
            <Row
              key={b.factor}
              name={NAMES[stage] ?? b.factor}
              signal={ready && signal}
              faint={!ready}
              detail={b.detail}
              value={!ready ? <Badge text={notReadyLabel(health)} /> : reference ? <Badge text="참고" /> : dlRow ? String(100 + b.delta) : fmtDelta(b.delta)}
              color={ready && !reference ? color : undefined}
            />
          );
        })}
      </ul>
      <div className="mt-2 flex items-baseline justify-between gap-3 rounded-[10px] bg-inset px-4 py-3.5">
        <span className="text-[15px] font-semibold md:text-[16px]">{mock ? "임시 점수" : "최종 점수"}</span>
        <span className="flex items-baseline gap-3">
          <SumLine result={result} dlMode={dlMode} />
          <span className="font-mono text-[22px] font-bold">{result.authenticity_score}</span>
        </span>
      </div>
      {mock && <p className="mt-2 text-[13px] text-muted">AI 모델 연결 전이라 합계와 다를 수 있어요</p>}
    </Panel>
  );
}

// 한 줄 (이름 · 설명 · 오른쪽 값)
function Row({ name, value, detail, color, signal, faint }: { name: string; value: ReactNode; detail?: string; color?: string; signal?: boolean; faint?: boolean }) {
  return (
    <li className="flex items-start justify-between gap-4 py-3.5">
      <div className="min-w-0">
        <p className={`flex items-center gap-2 text-[15px] font-medium md:text-[16px] ${faint ? "text-faint" : ""}`}>
          {signal && <SignalDot />}
          {name}
        </p>
        {detail && <p className={`mt-1 text-[13px] leading-relaxed md:text-[14px] ${signal ? "text-caution" : "text-muted"}`}>{detail}</p>}
      </div>
      <span className="shrink-0 font-mono text-[17px] font-semibold" style={color ? { color } : undefined}>
        {value}
      </span>
    </li>
  );
}

// 합계 식 ("48 −15 =" / "100 −7 ±0 ±0 −15 =")
// 1. dl 방식: 딥러닝 점수 + 점수에 들어간 줄(EXIF)만 → 참고 줄은 빼서 탐지 결과 표와 같은 식
function SumLine({ result, dlMode }: { result: AnalysisResult; dlMode: boolean }) {
  const b = result.breakdown;
  const parts = dlMode ? [String(100 + (b[0]?.delta ?? 0)), ...b.filter((x, i) => i > 0 && !isReferenceRow(x, i)).map((x) => fmtDelta(x.delta))] : ["100", ...b.map((x) => fmtDelta(x.delta))];
  return (
    <span className="font-mono text-[14px] text-muted">
      <span className="sr-only">점수 계산식:</span>
      {parts.join(" ")} =
    </span>
  );
}

// 의심 신호 점 (참고 줄 문구에 "의심" 이 있을 때) — RecompressCard 도 같이 씀
// 1. 점은 낭독기에서 숨기고(aria-hidden) 숨김 글자 "의심 신호" 를 대신 읽힘
export function SignalDot() {
  return (
    <>
      <span className="size-2 shrink-0 rounded-full bg-caution" aria-hidden="true" />
      <span className="sr-only">의심 신호:</span>
    </>
  );
}

// "참고" · "기능 구현 안됨" 작은 알약 (점수 자리에)
function Badge({ text }: { text: string }) {
  return <span className="rounded-full border border-line px-2.5 py-0.5 font-sans text-[13px] font-normal text-muted">{text}</span>;
}
