// 여러 화면에서 같이 쓰는 기본 부품 (카드, 칩, 버튼, NEW 배지)
// 1. 카드 구조: 바깥 카드(흰 바탕 + 얇은 테두리) → 안쪽 무대(stage) → 아래 제목줄 → 버튼 줄
// 2. 모양을 바꾸고 싶으면 여기만 고치면 모든 카드에 같이 적용됨
"use client";

import { motion } from "motion/react";
import type { ReactNode } from "react";

// 카드 전체 틀
export function Card({ children, className = "", wide = false }: { children: ReactNode; className?: string; wide?: boolean }) {
  return (
    <motion.li
      layout
      initial={{ opacity: 0, y: 16, scale: 0.98 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      exit={{ opacity: 0, scale: 0.96 }}
      transition={{ type: "spring", stiffness: 260, damping: 28 }}
      className={`flex min-w-0 flex-col rounded-panel border border-line bg-box p-2 ${wide ? "md:col-span-2" : ""} ${className}`}
    >
      {children}
    </motion.li>
  );
}

// 카드 안쪽 '무대' (그림·그래프가 들어가는 영역)
// 1. minH 로 최소 높이 지정 (기본 340px)
export function Stage({
  children,
  className = "",
  badge,
  minH = "min-h-[340px]",
}: {
  children: ReactNode;
  className?: string;
  badge?: ReactNode;
  minH?: string;
}) {
  return (
    <div className={`relative flex items-center justify-center overflow-hidden rounded-stage ${minH} ${className}`}>
      {badge && <div className="absolute left-4 top-4 z-10">{badge}</div>}
      {children}
    </div>
  );
}

// 카드 아래 제목줄
export function CardFooter({ title, sub, right }: { title: string; sub?: string; right?: ReactNode }) {
  return (
    <div className="flex items-start justify-between gap-3 px-3 pb-2 pt-3">
      <div className="min-w-0">
        <p className="truncate text-[14px] font-medium">{title}</p>
        {sub && <p className="truncate text-xs text-muted">{sub}</p>}
      </div>
      {right}
    </div>
  );
}

// 키보드(Tab)로 이동했을 때만 보이는 포커스 테두리 (ConsentCheck 체크박스와 같은 모양)
const FOCUS = "outline-none focus-visible:ring-2 focus-visible:ring-brand/40";

// 카드 맨 아래 작은 버튼
// 1. className 으로 높이·배치만 덧붙일 수 있음 (예: 분석하기 단계 선택 버튼) → 색·모양은 그대로 유지
// 2. active 를 넘기면 aria-pressed 로도 알림 → 화면 낭독기가 지금 선택된 탭·버튼을 읽음 (안 넘기면 속성 없음)
export function ActionButton({
  children,
  onClick,
  disabled,
  active,
  className = "",
}: {
  children: ReactNode;
  onClick?: () => void;
  disabled?: boolean;
  active?: boolean;
  className?: string;
}) {
  return (
    <motion.button
      type="button"
      whileTap={{ scale: 0.96 }}
      onClick={onClick}
      disabled={disabled}
      aria-pressed={active}
      className={`flex h-9 flex-1 items-center justify-center gap-1.5 rounded-card text-xs font-medium transition-colors ${FOCUS} ${
        active ? "bg-brand text-white" : "bg-inset text-muted hover:bg-chip hover:text-text disabled:opacity-40"
      } ${className}`}
    >
      {children}
    </motion.button>
  );
}

// 알약 모양 필터 칩. 선택된 칩의 배경이 미끄러지듯 이동함(layoutId)
// 1. disabled 면 흐리게 보이고 누를 수 없음 (예: 아직 가지 않은 단계)
export function Chip({
  label,
  active,
  onClick,
  group,
  disabled,
}: {
  label: string;
  active: boolean;
  onClick: () => void;
  group: string;
  disabled?: boolean;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      className={`relative flex h-7 shrink-0 items-center rounded-full px-3 text-[13px] transition-colors disabled:opacity-40 ${FOCUS} ${
        active ? "text-brand" : "bg-chip text-muted enabled:hover:text-text"
      }`}
    >
      {active && (
        <motion.span
          layoutId={`chip-${group}`}
          className="absolute inset-0 rounded-full bg-brand-soft ring-1 ring-brand/30"
          transition={{ type: "spring", stiffness: 400, damping: 32 }}
        />
      )}
      <span className="relative">{label}</span>
    </button>
  );
}

// 손글씨 느낌의 'new' 배지 (참고 사이트 스타일)
export function NewBadge({ text = "new" }: { text?: string }) {
  return (
    <span className="inline-flex h-5 -rotate-3 items-center rounded-[50%] border border-brand/60 px-2 font-mono text-[10px] italic leading-none text-brand">
      {text}
    </span>
  );
}

// 상태 알약 (예: "분석 완료", "캐시됨")
export function Pill({ children, color }: { children: ReactNode; color?: string }) {
  return (
    <span
      className="inline-flex h-8 items-center gap-2 rounded-full border border-line bg-inset px-3.5 text-[13px] font-medium"
      style={color ? { color } : undefined}
    >
      {children}
    </span>
  );
}
