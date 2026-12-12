// 결과 요약 카드 (결과 화면 맨 위, 가로 전체)
// 1. 어려운 용어 없이 결론 한 문장 → 판단 이유 → 해 볼 일 순서로 보여줌
//    → 점수·내역서·수치는 "자세히 보기" 안의 카드에 그대로 있음
// 2. 등급은 색 + 아이콘 + 글자로 같이 표시 → 색을 구분하기 어려워도 뜻이 전달됨
// 3. 판단 이유는 응답의 수치에서 만듦 (백엔드 형식 그대로)
//    → 딥러닝 실사 확률 구간(0.80 / 0.55 / 0.30, lib/breakdown.ts 의 dlTierColor 와 같음), 메타데이터 상태(-1 / 0 / +1), 조작 범위
// 4. "이 결과만으로 단정하지 마세요" 를 항상 보여줌 → 판별이 틀릴 수 있음을 알림
// 5. Mock 결과면 결론 대신 "시험용 임시 결과" 로 표시하고 색을 회색으로 → 가짜 판정이 진짜처럼 보이지 않음
"use client";

import { CircleCheck, CircleHelp, OctagonAlert, TriangleAlert, type LucideIcon } from "lucide-react";
import { motion } from "motion/react";
import { GRADE_INFO } from "@/lib/grade";
import { isMock, resultStageReady } from "@/lib/stages";
import type { AnalysisResult, Grade } from "@/lib/types";
import { useHealth } from "@/lib/useHealth";
import { Card } from "../ui";

// 등급별 결론 문장·아이콘·해 볼 일
export const VERDICT: Record<Grade, { title: string; sub: string; icon: LucideIcon; todo: string[] }> = {
  SAFE_LIKELY_REAL: {
    title: "실제로 찍은 사진으로 보여요",
    sub: "AI로 만든 흔적이 뚜렷하지 않아요.",
    icon: CircleCheck,
    todo: ["처음 올린 곳이나 찍은 사람을 확인하면 더 확실해요."],
  },
  CAUTION_EDITED_OR_RECOMPRESSED: {
    title: "확실하게 말하기 어려워요",
    sub: "여러 번 저장되거나 고쳐졌을 수 있고, 판단할 단서가 부족해요.",
    icon: CircleHelp,
    todo: ["원본 파일을 구할 수 있다면 원본으로 다시 확인해 보세요.", "처음 올린 사람이나 출처를 찾아보세요."],
  },
  WARNING_AI_SUSPECTED: {
    title: "AI로 만든 사진일 수 있어요",
    sub: "AI로 만든 사진에서 보이는 신호가 있어요.",
    icon: TriangleAlert,
    todo: ["처음 올린 사람이나 출처를 찾아보세요.", "같은 장면을 찍은 다른 사진이나 기사가 있는지 찾아보세요."],
  },
  DANGER_HIGHLY_LIKELY_AI: {
    title: "AI로 만든 사진일 가능성이 높아요",
    sub: "AI로 만든 사진에서 보이는 신호가 강해요.",
    icon: OctagonAlert,
    todo: ["퍼뜨리기 전에 출처를 꼭 확인하세요.", "같은 장면을 찍은 다른 사진이나 기사가 있는지 찾아보세요."],
  },
};

// 판단 이유 문장 만들기
// 1. 딥러닝: 실사 확률 구간별 한 줄
// 2. 촬영 정보: AI 표시(-1) / 카메라 기록(+1) / 없음(0, 감점하지 않았다는 말까지)
// 3. 부분 편집 의심이면 한 줄 추가 → 사진 카드의 [의심 부분] 탭으로 이어짐
// 4. 딥러닝 단계가 준비 안 됐으면(Mock·모델 연결 전) 딥러닝 줄은 뺌 → 가짜 확률로 문장을 만들지 않음
export function reasons(result: AnalysisResult, dlReady: boolean): string[] {
  const p = result.metrics.dl_human_prob;
  const out: string[] = [];
  if (dlReady)
    out.push(
      p >= 0.8
      ? "AI 그림에서 보이는 특징이 거의 없어요."
      : p >= 0.55
        ? "AI 그림에서 보이는 특징이 조금 있어요."
        : p >= 0.3
          ? "AI 그림에서 보이는 특징이 꽤 있어요."
          : "AI 그림에서 보이는 특징이 많아요.",
    );
  const meta = result.metrics.meta_status_code;
  if (meta < 0) out.push("파일 안에 AI로 만들었다는 표시가 남아 있어요.");
  else if (meta > 0) out.push("파일 안에 카메라로 찍은 기록이 남아 있어요.");
  else out.push("파일 안에 촬영 기록이 없어요. 메신저·SNS를 거치면 흔히 지워져서 판단에 쓰지 않았어요.");
  if (result.manipulation_scope === "LOCAL_EDIT_SUSPECTED") {
    out.push(
      result.visual_artifacts.ghost_url
        ? "사진 일부에서 고친 흔적이 보여요. 아래 사진의 [의심 부분]에서 위치를 볼 수 있어요."
        : "사진 일부에서 고친 흔적이 보여요. 아래 사진의 [고친 흔적]을 참고하세요.",
    );
  }
  return out;
}

export function SummaryCard({ result, mock: mockProp }: { result: AnalysisResult; mock?: boolean }) {
  const { health } = useHealth();
  const mock = mockProp ?? isMock(health);
  const v = VERDICT[result.grade];
  const grade = GRADE_INFO[result.grade];
  const color = mock ? "var(--color-faint)" : grade.color;
  const Icon = mock ? CircleHelp : v.icon;
  const score = result.authenticity_score;

  return (
    <Card wide>
      <div className="flex flex-col gap-6 p-4 md:p-6">
        {/* 결론 */}
        <div className="flex items-start gap-3.5">
          <span className="mt-0.5 flex size-11 shrink-0 items-center justify-center rounded-full" style={{ background: `color-mix(in srgb, ${color} 16%, transparent)`, color }}>
            <Icon size={24} aria-hidden="true" />
          </span>
          <div className="min-w-0">
            <p className="text-[13px] font-medium" style={{ color }}>
              {mock ? "시험용 임시 결과" : `${grade.short} 단계`}
            </p>
            <h2 className="mt-0.5 text-[22px] font-semibold leading-snug tracking-[-0.01em] md:text-2xl">
              {mock ? "아직 AI 판별 모델이 연결되지 않았어요" : v.title}
            </h2>
            <p className="mt-1 text-[15px] leading-relaxed text-muted">
              {mock ? "지금 점수는 화면 확인용 임시 값이에요. 판단에 쓰지 마세요." : v.sub}
            </p>
          </div>
        </div>

        {/* 점수 막대 */}
        <ScoreScale score={score} color={color} />

        <div className="grid gap-5 md:grid-cols-2">
          <Section title="이렇게 판단했어요" items={reasons(result, resultStageReady(health, "dl", mock))} />
          <Section title="이렇게 해 보세요" items={[...v.todo, "이 결과는 참고용이에요. 이것만으로 진짜·가짜를 단정하지 마세요."]} />
        </div>
      </div>
    </Card>
  );
}

// 점수 막대 (왼쪽 AI 쪽 → 오른쪽 진짜 쪽, 4구간 색 + 점수 위치 표시)
// 1. 구간 경계는 등급 경계(30 / 55 / 80)와 같음
// 2. 화면 낭독기에는 "100점 만점에 N점, 높을수록 실제 사진에 가까움" 으로 읽힘
function ScoreScale({ score, color }: { score: number; color: string }) {
  const parts = [
    { w: 30, c: "var(--color-danger)" },
    { w: 25, c: "var(--color-warning)" },
    { w: 25, c: "var(--color-caution)" },
    { w: 20, c: "var(--color-safe)" },
  ];
  return (
    <div role="img" aria-label={`100점 만점에 ${score}점, 높을수록 실제 사진에 가까움`}>
      <div className="flex items-baseline justify-between text-[13px] text-muted">
        <span>AI로 만든 쪽</span>
        <span>
          <span className="text-[17px] font-semibold text-text">{score}</span>점 / 100
        </span>
        <span>실제 사진 쪽</span>
      </div>
      <div className="relative mt-2">
        <div className="flex h-2.5 gap-0.5 overflow-hidden rounded-full opacity-35">
          {parts.map((p) => (
            <span key={p.w + p.c} style={{ width: `${p.w}%`, background: p.c }} />
          ))}
        </div>
        <motion.span
          className="absolute top-1/2 size-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-black"
          style={{ background: color }}
          initial={{ left: "0%" }}
          animate={{ left: `${Math.min(100, Math.max(0, score))}%` }}
          transition={{ duration: 1, ease: [0.16, 1, 0.3, 1] }}
        />
      </div>
    </div>
  );
}

// 제목 + 점 목록
function Section({ title, items }: { title: string; items: string[] }) {
  return (
    <div className="rounded-stage bg-inset p-4">
      <h3 className="text-[15px] font-semibold">{title}</h3>
      <ul className="mt-2.5 flex flex-col gap-2">
        {items.map((t) => (
          <li key={t} className="flex gap-2 text-[15px] leading-relaxed text-muted">
            <span className="mt-[0.6em] size-1.5 shrink-0 rounded-full bg-faint" aria-hidden="true" />
            <span>{t}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
