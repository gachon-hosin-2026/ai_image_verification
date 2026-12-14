// 여러 화면에서 같이 쓰는 기본 부품 (리포트 카드 Panel, 의심 영역 지도용 카드·무대·제목줄·버튼)
// 1. 카드 구조: 바깥 카드(흰 바탕 + 얇은 테두리) → 안쪽 무대(stage) → 아래 제목줄 → 버튼 줄
// 2. 모양을 바꾸고 싶으면 여기만 고치면 모든 카드에 같이 적용됨
"use client";

import { motion } from "motion/react";
import type { KeyboardEvent, ReactNode } from "react";

// 탭 줄 키보드 조작 (WAI-ARIA 탭 방식)
// 1. ←/→ 로 옆 탭, Home/End 로 처음·끝 탭을 고르고 그 탭으로 포커스를 옮김 (끝에서는 반대쪽으로 돌아감)
//    → 마우스로 탭을 누를 때는 그대로라서 입력칸 autoFocus 가 동작함
// 2. 탭 버튼은 고른 탭만 tabIndex=0 → Tab 키로는 탭 줄에 한 번만 들어오고, 그 안에서는 방향키로 움직임
export function onTabKeys<T extends string>(ids: readonly T[], current: T, select: (id: T) => void) {
  return (e: KeyboardEvent<HTMLElement>) => {
    const i = ids.indexOf(current);
    const next = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: ids.length - 1 }[e.key];
    if (next === undefined) return;
    e.preventDefault();
    const j = (next + ids.length) % ids.length;
    select(ids[j]);
    // 화면이 다시 그려진 뒤 포커스 → 새 탭 안의 autoFocus 입력칸이 포커스를 가져가도 탭에 남음 (방향키를 계속 쓸 수 있게)
    const tab = e.currentTarget.querySelectorAll<HTMLElement>('[role="tab"]')[j];
    requestAnimationFrame(() => tab?.focus());
  };
}

// 탭 버튼 포커스 표시 (키보드로 왔을 때만 안쪽 테두리)
export const TAB_FOCUS = "focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-brand/60";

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

// 리포트 화면용 카드 (흰 바탕 + 테두리, 위에 제목·설명 → 내용)
// 1. 세부 정보 탭의 점수 계산·재압축 테스트·세부 수치가 같이 씀 → 결과 요약·피드백 카드와 같은 글자 크기
export function Panel({ title, sub, right, children, className = "" }: { title: string; sub?: string; right?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`min-w-0 rounded-[16px] border border-line bg-white p-5 md:p-6 ${className}`}>
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <h3 className="text-[17px] font-bold md:text-[18px]">{title}</h3>
          {sub && <p className="mt-1 text-[14px] leading-relaxed text-muted md:text-[15px]">{sub}</p>}
        </div>
        {right}
      </div>
      <div className="mt-5">{children}</div>
    </section>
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
