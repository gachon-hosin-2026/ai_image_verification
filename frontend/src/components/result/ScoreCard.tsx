// 진위 점수 카드 (원형 게이지 + 숫자 카운트업 + 등급)
// 1. 점수만큼 원이 채워지고 숫자가 0 → 점수로 올라감
// 2. 색은 등급 색 (초록=실사, 빨강=AI)
// 3. 조작 범위를 등급 알약 옆의 테두리 알약으로 표시 ("조작 범위 · 뚜렷한 흔적 없음 / 부분 편집 의심 / AI 전면 생성 의심")
//    → 색 채운 등급 알약과 모양·글자가 달라서 두 판정이 같은 말을 반복하거나 서로 어긋나 보이지 않음
// 4. 아래쪽 설명에 파일 이름·URL 과 사진 출처(고른 경우)를 같이 표시
// 5. mock 은 Home 이 넘겨줌(기록을 열면 그 기록을 만든 때의 모드) → 없으면 지금 서버 모드
// 6. 조작 범위가 "부분 편집 의심" 이면 알약 아래에 증거 카드로 이어지는 안내 한 줄 (실제 모드만)
//    → 의심 영역 지도가 있으면 [의심 영역] 탭(EvidenceCard 가 그 탭으로 열림), 없으면(JPEG 아님·칠할 곳 없음·24MP 초과 등) ELA 비교 탭을 보라고 안내
// 7. Mock 모드면 "임시 점수 (AI 모델 연결 전)" 알약을 붙이고, 점수 링은 회색, 등급·조작 범위 배지는 회색 + "(임시)" 로 흐리게 표시
//    → 실사 사진에 가짜 "AI 생성 의심" 이 진짜 판정처럼 보이지 않게 (실제 모드는 등급 색 그대로)
"use client";

import { Check, Copy, Zap } from "lucide-react";
import { animate, motion, useMotionValue, useTransform } from "motion/react";
import { useEffect, useState } from "react";
import { GRADE_INFO, SCOPE_INFO } from "@/lib/grade";
import { findSource, type SourceType } from "@/lib/sources";
import { isMock } from "@/lib/stages";
import type { AnalysisResult } from "@/lib/types";
import { useHealth } from "@/lib/useHealth";
import { ActionButton, Card, CardFooter, Pill, Stage } from "../ui";

const R = 92;
const C = 2 * Math.PI * R;

export function ScoreCard({
  result,
  source,
  sourceType,
  mock: mockProp,
}: {
  result: AnalysisResult;
  source: string;
  sourceType?: SourceType;
  mock?: boolean;
}) {
  const origin = findSource(sourceType);
  const grade = GRADE_INFO[result.grade];
  const scope = SCOPE_INFO[result.manipulation_scope];
  const value = useMotionValue(0);
  const shown = useTransform(value, (v) => Math.round(v));
  const dash = useTransform(value, (v) => C - (C * v) / 100);
  const [copied, setCopied] = useState(false);
  const health = useHealth().health;
  const mock = mockProp ?? isMock(health);
  const badgeColor = mock ? "var(--color-faint)" : grade.color; // Mock 이면 점수 링·등급 배지를 회색으로 흐리게

  useEffect(() => {
    value.set(0);
    const ctrl = animate(value, result.authenticity_score, { duration: 1.4, ease: [0.16, 1, 0.3, 1] });
    return () => ctrl.stop();
  }, [result.analysis_id, result.authenticity_score, value]);

  const copy = async () => {
    await navigator.clipboard.writeText(JSON.stringify(result, null, 2));
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  return (
    <Card>
      <Stage>
        <div className="flex flex-col items-center">
          <div className="relative size-[230px]">
            <svg viewBox="0 0 220 220" className="size-full -rotate-90 overflow-visible">
              <circle cx="110" cy="110" r={R} fill="none" stroke="rgb(255 255 255 / 0.06)" strokeWidth="14" />
              <motion.circle
                cx="110"
                cy="110"
                r={R}
                fill="none"
                stroke={badgeColor}
                strokeWidth="14"
                strokeLinecap="round"
                strokeDasharray={C}
                style={{ strokeDashoffset: dash, filter: `drop-shadow(0 0 12px ${badgeColor})` }}
              />
            </svg>
            <div className="absolute inset-0 flex flex-col items-center justify-center">
              <motion.span className="font-mono text-[64px] font-medium leading-none tracking-tighter">{shown}</motion.span>
              <span className="mt-1 text-xs text-muted">/ 100</span>
            </div>
          </div>
          <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.9 }} className="mt-5 flex flex-wrap justify-center gap-2">
            <Pill color={badgeColor}>
              <span className="size-2 rounded-full" style={{ background: badgeColor }} />
              {grade.label} · {grade.short}
              {mock && " (임시)"}
            </Pill>
            <span className="inline-flex h-8 items-center gap-2 rounded-full border border-line px-3.5 text-[13px] text-muted">
              <span className="size-2 rounded-full" style={{ background: mock ? "var(--color-faint)" : scope.color }} />
              <span>
                조작 범위 · <span className={mock ? "" : "text-text"}>{scope.label}</span>
                {mock && " (임시)"}
              </span>
            </span>
            {mock && <Pill color="var(--color-muted)">임시 점수 (AI 모델 연결 전)</Pill>}
          </motion.div>
          {!mock && result.manipulation_scope === "LOCAL_EDIT_SUSPECTED" && (
            <motion.p
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ delay: 1.1 }}
              className="mt-3 max-w-[300px] text-center text-[12px] leading-snug text-muted"
            >
              {result.visual_artifacts.ghost_url
                ? "시각 증거의 [의심 영역] 탭에서 위치를 확인하세요"
                : "이 사진은 의심 영역 지도가 없어요 ·시각 증거의 [ELA 비교] 탭을 참고하세요"}
            </motion.p>
          )}
        </div>
      </Stage>
      <CardFooter
        title="진위 점수"
        sub={`높을수록 실제 촬영에 가까움 · ${source}${origin ? ` · ${origin.short}` : ""}`}
        right={
          <span className="flex shrink-0 items-center gap-1 font-mono text-[11px] text-faint">
            {result.cached && <Zap size={11} className="text-caution" />}
            {result.cached ? "캐시" : `${result.latency_ms}ms`}
          </span>
        }
      />
      <div className="flex gap-1.5">
        <ActionButton onClick={copy}>
          {copied ? <Check size={13} /> : <Copy size={13} />}
          {copied ? "복사됨" : "결과 JSON 복사"}
        </ActionButton>
      </div>
    </Card>
  );
}
