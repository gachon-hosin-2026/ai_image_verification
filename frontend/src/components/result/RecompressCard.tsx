// SNS 재압축 테스트 카드
// 1. 버튼을 누르면 백엔드가 원본을 50% 축소 + JPEG 75 로 재압축해 다시 분석
// 2. 원본 점수 → 재압축 점수를 나란히 보여줌. 그래서 카톡·인스타로 퍼진 뒤에도 판정이 유지되는지 확인 가능
//    → Mock 모드면 점수가 가짜라서 회색 + "(임시)" 로 흐리게 (리포트 화면과 같은 규칙)
// 3. 아래에 단계별 변화 4줄 (딥러닝·FFT·ELA·EXIF): "원본 점수 → 재압축 점수" + 재압축 쪽 설명 한 줄
//    → 값이 바뀐 줄은 강조, 준비 안 된 단계는 회색 "구현 안됨" → 재압축이 어느 단계 판정을 바꿨는지 바로 보임
// 4. 응답에 원본·재압축 분석 결과 전체가 들어 있어서 백엔드 변경 없이 화면에서만 비교함
// 5. 조작 범위가 바뀌면 점수 아래에 "조작 범위: A → B" 한 줄 (ScopeChange)
// 6. originMock = 원본 결과를 만든 때의 모드(Home 이 넘김, 기록이면 저장된 모드). 재압축 결과는 지금 서버가 만들어서 지금 모드로 표시
//    → 원본이 예전 Mock 결과인데 지금 서버가 실제 모드면 "예전 임시 결과라 비교가 정확하지 않아요" 한 줄 (테스트 기능은 그대로)
"use client";

import { ArrowRight, Repeat2 } from "lucide-react";
import { motion } from "motion/react";
import { useState } from "react";
import { recompressTest } from "@/lib/api";
import { fmtDelta, hasSignal, isDlMode, isReferenceRow } from "@/lib/breakdown";
import { GRADE_INFO, SCOPE_INFO } from "@/lib/grade";
import { BREAKDOWN_STAGES, isMock, notReadyLabel, stageReady } from "@/lib/stages";
import type { AnalysisResult, Health, RecompressResult, Scope } from "@/lib/types";
import { useHealth } from "@/lib/useHealth";
import { Panel } from "../ui";
import { NAMES, SignalDot } from "./BreakdownCard";

// 점수 하나 (원본 / 재압축 후)
// 1. mock 이면 등급 색 대신 회색 + 등급 이름 뒤에 "(임시)" → 가짜 점수를 실제 판정으로 오해하지 않게
function Score({ label, score, grade, mock }: { label: string; score: number; grade: AnalysisResult["grade"]; mock: boolean }) {
  const color = mock ? "var(--color-faint)" : GRADE_INFO[grade].color;
  return (
    <div className="flex flex-col items-center">
      <span className="text-[14px] text-muted">{label}</span>
      <span className="mt-2 font-mono text-[40px] font-bold leading-none" style={{ color }}>
        {score}
      </span>
      <span className="mt-2 text-[14px] font-semibold" style={{ color }}>
        {GRADE_INFO[grade].short}
        {mock && " (임시)"}
      </span>
    </div>
  );
}

// 단계별 변화 4줄
// 1. breakdown 은 항상 [딥러닝, FFT, ELA, EXIF] 순서 → 같은 자리끼리 비교 (BREAKDOWN_STAGES)
// 2. 점수나 설명이 바뀐 줄은 왼쪽 흰 막대 + 밝은 글자, 그대로인 줄은 흐리게
// 3. 준비 안 된 단계는 숫자 대신 회색 "구현 안됨" (서버 상태 확인 전이면 "확인 중")
// 4. 실제 모드(dl 점수 방식) 내역서면 점수 카드·점수 근거와 같은 규칙
//    → FFT·ELA 참고 줄: "±0 → ±0" 대신 "참고" 알약, 문구가 바뀌었을 때만 강조, 문구에 "의심" 이 있으면 주의 색 점
//    → EXIF 줄은 문구가 "(참고, 중립)" 으로 끝나도 점수에 들어가는 일반 줄 (isReferenceRow)
//    → 딥러닝 줄: 점수 계산 카드처럼 딥러닝 점수(48 → 42)로 보여주고, 아래에 "실사 확률 48% → 42%"
// 5. 줄 이름은 점수 계산 카드와 같은 이름(NAMES)
function StageChanges({ original, recompressed, health }: { original: AnalysisResult; recompressed: AnalysisResult; health: Health | null }) {
  const dlMode = isDlMode(recompressed.breakdown);
  return (
    <div className="mt-6 flex w-full flex-col gap-2">
      {recompressed.breakdown.map((after, i) => {
        const before = original.breakdown[i];
        const ready = stageReady(health, BREAKDOWN_STAGES[i]);
        const reference = dlMode && isReferenceRow(after, i);
        const signal = reference && hasSignal(after.detail);
        const dlRow = dlMode && BREAKDOWN_STAGES[i] === "dl";
        const changed = ready && !!before && (before.delta !== after.delta || before.detail !== after.detail);
        return (
          <div
            key={after.factor}
            className={`rounded-[10px] border-l-[3px] bg-inset px-4 py-3 ${changed ? "border-brand" : "border-transparent"}`}
          >
            <div className="flex items-baseline justify-between gap-3 text-[15px]">
              <span className={`flex items-center gap-1.5 ${ready ? (changed ? "text-text" : "text-muted") : "text-faint"}`}>
                {ready && signal && <SignalDot />}
                {NAMES[BREAKDOWN_STAGES[i]] ?? after.factor}
              </span>
              {!ready ? (
                <span className="shrink-0 text-[13px] text-faint">{notReadyLabel(health, true)}</span>
              ) : reference ? (
                <span className="shrink-0 rounded-full border border-line px-2.5 text-[13px] text-muted">참고</span>
              ) : (
                <span className={`shrink-0 font-mono ${changed ? "text-text" : "text-muted"}`}>
                  {dlRow
                    ? `${before ? 100 + before.delta : "?"} → ${100 + after.delta}`
                    : `${before ? fmtDelta(before.delta) : "?"} → ${fmtDelta(after.delta)}`}
                </span>
              )}
            </div>
            {ready && dlRow && (
              <p className={`mt-1 font-mono text-[13px] ${changed ? "text-muted" : "text-faint"}`}>
                실사 확률 {pct(original.metrics.dl_human_prob)} → {pct(recompressed.metrics.dl_human_prob)}
              </p>
            )}
            {ready && (
              <p className={`mt-1 text-[13px] leading-relaxed ${signal ? "text-caution" : changed ? "text-muted" : "text-faint"}`}>{after.detail}</p>
            )}
          </div>
        );
      })}
    </div>
  );
}

// 실사 확률 0~1 → "93%"
function pct(p: number): string {
  return `${Math.round(p * 100)}%`;
}

// 조작 범위 변화 한 줄 ("조작 범위: 뚜렷한 흔적 없음 → 부분 편집 의심")
// 1. 원본과 재압축 후 판정이 다를 때만 보임 → 재압축이 판정 종류를 바꿨는지 바로 알 수 있음
// 2. mock 이면 "(임시)" → 가짜 판정 변화를 실제처럼 보이지 않게
function ScopeChange({ before, after, mock }: { before: Scope; after: Scope; mock: boolean }) {
  if (before === after) return null;
  return (
    <p className="mt-3 text-center text-[14px] text-muted">
      조작 범위: {SCOPE_INFO[before].label} → <span className={mock ? "" : "text-text"}>{SCOPE_INFO[after].label}</span>
      {mock && " (임시)"}
    </p>
  );
}

export function RecompressCard({ result, originMock }: { result: AnalysisResult; originMock?: boolean }) {
  const { health } = useHealth();
  const mock = isMock(health); // 재압축 결과 = 지금 서버가 만듦
  const before = originMock ?? mock; // 원본 결과 = 그 결과를 만든 때의 모드
  const staleOrigin = before && !mock;
  const [data, setData] = useState<RecompressResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const run = async () => {
    setLoading(true);
    setError(null);
    try {
      setData(await recompressTest(result.analysis_id));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  };

  const button = (
    <button
      onClick={run}
      disabled={loading}
      className="flex h-11 shrink-0 items-center justify-center gap-2 rounded-[10px] border border-brand/40 bg-brand-soft px-5 text-[15px] font-semibold text-brand outline-none hover:bg-brand/10 focus-visible:ring-4 focus-visible:ring-brand/20 disabled:opacity-60"
    >
      <motion.span
        animate={loading ? { rotate: 360 } : { rotate: 0 }}
        transition={loading ? { repeat: Infinity, duration: 1, ease: "linear" } : {}}
        className="flex"
      >
        <Repeat2 size={18} />
      </motion.span>
      {loading ? "테스트 중…" : data ? "다시 테스트" : "테스트 실행"}
    </button>
  );

  return (
    <Panel title="메신저로 보낸 뒤에도 같을까?" sub="카톡·인스타처럼 사진을 절반으로 줄이고 JPEG 품질 75로 다시 저장한 뒤 다시 판별해요.">
      {data ? (
        <motion.div initial={{ opacity: 0, scale: 0.97 }} animate={{ opacity: 1, scale: 1 }} className="flex w-full flex-col items-center">
          <div className="flex items-center gap-8 md:gap-12">
            <Score label="원본" score={data.original_score} grade={data.original.grade} mock={before} />
            <ArrowRight className="text-faint" />
            <Score label="재압축 후" score={data.recompressed_score} grade={data.recompressed.grade} mock={mock} />
          </div>
          <span className="mt-5 inline-flex h-8 items-center rounded-full bg-inset px-4 font-mono text-[14px] ring-1 ring-line">
            변화 {fmtDelta(data.score_diff)}점{(mock || before) && " (임시)"}
          </span>
          {staleOrigin && <p className="mt-3 text-center text-[14px] text-caution">예전 임시 결과라 비교가 정확하지 않아요</p>}
          <ScopeChange before={data.original.manipulation_scope} after={data.recompressed.manipulation_scope} mock={mock || before} />
          <StageChanges original={data.original} recompressed={data.recompressed} health={health} />
          <div className="mt-5">{button}</div>
        </motion.div>
      ) : (
        <div className="flex flex-col items-start gap-3">
          {button}
        </div>
      )}
      {error && <p className="mt-3 text-[14px] text-danger">{error}</p>}
    </Panel>
  );
}
