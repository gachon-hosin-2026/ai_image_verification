// SNS 재압축 테스트 카드
// 1. 버튼을 누르면 백엔드가 원본을 50% 축소 + JPEG 75 로 재압축해 다시 분석
// 2. 원본 점수 → 재압축 점수를 나란히 보여줌. 그래서 카톡·인스타로 퍼진 뒤에도 판정이 유지되는지 확인 가능
//    → Mock 모드면 점수가 가짜라서 회색 + "(임시)" 로 흐리게 (ScoreCard 와 같은 규칙)
// 3. 아래에 단계별 변화 4줄 (딥러닝·FFT·ELA·EXIF): "원본 점수 → 재압축 점수" + 재압축 쪽 설명 한 줄
//    → 값이 바뀐 줄은 강조, 준비 안 된 단계는 회색 "구현 안됨" → 재압축이 어느 단계 판정을 바꿨는지 바로 보임
// 4. 응답에 원본·재압축 분석 결과 전체가 들어 있어서 백엔드 변경 없이 화면에서만 비교함
"use client";

import { ArrowRight, Repeat2 } from "lucide-react";
import { motion } from "motion/react";
import { useState } from "react";
import { recompressTest } from "@/lib/api";
import { GRADE_INFO } from "@/lib/grade";
import { BREAKDOWN_STAGES, isMock, notReadyLabel, stageReady } from "@/lib/stages";
import type { AnalysisResult, BreakdownItem, Health, RecompressResult } from "@/lib/types";
import { useHealth } from "@/lib/useHealth";
import { ActionButton, Card, CardFooter, Stage } from "../ui";

// 점수 기여분 → 글자 ("±0" / "+5" / "-10")
function fmtDelta(delta: number): string {
  return delta === 0 ? "±0" : delta > 0 ? `+${delta}` : `${delta}`;
}

// 점수 하나 (원본 / 재압축 후)
// 1. mock 이면 등급 색 대신 회색 + 등급 이름 뒤에 "(임시)" → 가짜 점수를 실제 판정으로 오해하지 않게
function Score({ label, score, grade, mock }: { label: string; score: number; grade: AnalysisResult["grade"]; mock: boolean }) {
  const color = mock ? "var(--color-faint)" : GRADE_INFO[grade].color;
  return (
    <div className="flex flex-col items-center">
      <span className="text-xs text-muted">{label}</span>
      <span className="mt-1.5 font-mono text-[36px] leading-none" style={{ color }}>
        {score}
      </span>
      <span className="mt-1.5 text-[12px] text-muted">
        {GRADE_INFO[grade].label}
        {mock && " (임시)"}
      </span>
    </div>
  );
}

// 단계별 변화 4줄
// 1. breakdown 은 항상 [딥러닝, FFT, ELA, EXIF] 순서 → 같은 자리끼리 비교 (BREAKDOWN_STAGES)
// 2. 점수나 설명이 바뀐 줄은 왼쪽 흰 막대 + 밝은 글자, 그대로인 줄은 흐리게
// 3. 준비 안 된 단계는 숫자 대신 회색 "구현 안됨" (서버 상태 확인 전이면 "확인 중")
function StageChanges({ original, recompressed, health }: { original: BreakdownItem[]; recompressed: BreakdownItem[]; health: Health | null }) {
  return (
    <div className="mt-5 flex w-full flex-col gap-1.5">
      {recompressed.map((after, i) => {
        const before = original[i];
        const ready = stageReady(health, BREAKDOWN_STAGES[i]);
        const changed = ready && !!before && (before.delta !== after.delta || before.detail !== after.detail);
        return (
          <div
            key={after.factor}
            className={`rounded-card border-l-2 bg-inset px-3 py-2 ${changed ? "border-white" : "border-transparent"}`}
          >
            <div className="flex items-baseline justify-between gap-3 text-[13px]">
              <span className={ready ? (changed ? "text-text" : "text-muted") : "text-faint"}>{after.factor}</span>
              {ready ? (
                <span className={`shrink-0 font-mono ${changed ? "text-text" : "text-muted"}`}>
                  {before ? fmtDelta(before.delta) : "?"} → {fmtDelta(after.delta)}
                </span>
              ) : (
                <span className="shrink-0 text-[11px] text-faint">{notReadyLabel(health, true)}</span>
              )}
            </div>
            {ready && <p className={`mt-0.5 truncate text-[11px] ${changed ? "text-muted" : "text-faint"}`}>{after.detail}</p>}
          </div>
        );
      })}
    </div>
  );
}

export function RecompressCard({ result }: { result: AnalysisResult }) {
  const { health } = useHealth();
  const mock = isMock(health);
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

  return (
    <Card>
      <Stage className="p-5">
        {data ? (
          <motion.div initial={{ opacity: 0, scale: 0.95 }} animate={{ opacity: 1, scale: 1 }} className="flex w-full flex-col items-center">
            <div className="flex items-center gap-8">
              <Score label="원본" score={data.original_score} grade={data.original.grade} mock={mock} />
              <ArrowRight className="text-faint" />
              <Score label="재압축 후" score={data.recompressed_score} grade={data.recompressed.grade} mock={mock} />
            </div>
            <span className="lift mt-4 inline-flex h-7 items-center rounded-full bg-chip-on px-3 font-mono text-[12px]">
              변화 {data.score_diff > 0 ? `+${data.score_diff}` : data.score_diff}점{mock && " (임시)"}
            </span>
            <StageChanges original={data.original.breakdown} recompressed={data.recompressed.breakdown} health={health} />
            {error && <p className="mt-3 text-[12px] text-danger">{error}</p>}
          </motion.div>
        ) : (
          <div className="flex flex-col items-center px-8 text-center">
            <motion.div
              animate={loading ? { rotate: 360 } : { rotate: 0 }}
              transition={loading ? { repeat: Infinity, duration: 1, ease: "linear" } : {}}
              className="lift flex size-14 items-center justify-center rounded-[16px] bg-chip-on"
            >
              <Repeat2 size={22} strokeWidth={1.7} />
            </motion.div>
            <p className="mt-4 text-[15px] font-medium">카톡·인스타로 공유되면 어떻게 될까?</p>
            <p className="mt-1 text-[13px] text-muted">50% 축소 + JPEG 품질 75로 재압축 후 다시 분석합니다</p>
            {error && <p className="mt-3 text-[12px] text-danger">{error}</p>}
          </div>
        )}
      </Stage>
      <CardFooter title="SNS 재압축 테스트" sub="판정이 재압축에도 버티는지 · 단계별로 무엇이 바뀌었는지 확인" />
      <div className="flex gap-1.5">
        <ActionButton onClick={run} disabled={loading}>
          {loading ? "테스트 중…" : data ? "다시 테스트" : "테스트 실행"}
        </ActionButton>
      </div>
    </Card>
  );
}
