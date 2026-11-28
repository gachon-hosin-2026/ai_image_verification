// 로고·서비스 이름 홈 버튼 (넓은 화면용 상자 + 좁은 화면용 한 줄)
// 1. 로고 + 가제를 누르면 onHome → Home 이 결과·오류·필터를 비우고 '분석하기' 1단계로 되돌림
// 2. HomeBox: 넓은 화면에서 왼쪽 열 맨 위, 사이드바 메뉴 패널과 분리된 작은 상자 → 사이드바와 같이 고정되어 본문을 가리지 않음
// 3. MobileBar: 사이드바가 숨겨지는 좁은 화면에서 본문 맨 위 한 줄 → 고정하지 않아 스크롤하면 같이 올라감
"use client";

import { APP_NAME, APP_SUB } from "@/lib/brand";
import type { View } from "./Sidebar";
import { Chip } from "./ui";

const MOBILE_NAV: { id: View; label: string }[] = [
  { id: "analyze", label: "분석" },
  { id: "history", label: "기록" },
  { id: "guide", label: "안내" },
];

const FOCUS = "outline-none focus-visible:ring-2 focus-visible:ring-white/40";

// 넓은 화면: 왼쪽 열 맨 위 홈 상자 (로고 + 가제 + 부제)
export function HomeBox({ onHome }: { onHome: () => void }) {
  return (
    <button
      type="button"
      onClick={onHome}
      aria-label={`${APP_NAME} 처음 화면으로`}
      className={`flex shrink-0 items-center gap-2.5 rounded-panel bg-panel p-4 text-left ${FOCUS}`}
    >
      <Logo />
      <span className="min-w-0 leading-[1.05]">
        <span className="block text-[15px] font-semibold tracking-tight">{APP_NAME}</span>
        <span className="block truncate text-[11px] text-muted">{APP_SUB}</span>
      </span>
    </button>
  );
}

// 좁은 화면: 본문 맨 위 한 줄 (로고 + 가제 홈 버튼, 오른쪽에 분석/기록/안내 칩)
export function MobileBar({ view, onView, onHome }: { view: View; onView: (v: View) => void; onHome: () => void }) {
  return (
    <div className="mb-6 flex items-center gap-2 lg:hidden">
      <button
        type="button"
        onClick={onHome}
        aria-label={`${APP_NAME} 처음 화면으로`}
        className={`flex min-w-0 items-center gap-2 rounded-card ${FOCUS}`}
      >
        <Logo size={26} />
        <span className="truncate text-[15px] font-semibold">{APP_NAME}</span>
      </button>
      <div className="ml-auto flex gap-1">
        {MOBILE_NAV.map((m) => (
          <Chip key={m.id} group="mobile-nav" label={m.label} active={view === m.id} onClick={() => onView(m.id)} />
        ))}
      </div>
    </div>
  );
}

// 로고: 돋보기 안에 반쪽 픽셀 (실사 vs AI)
export function Logo({ size = 30 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" fill="none" aria-hidden className="shrink-0">
      <rect width="32" height="32" rx="8" fill="white" />
      <circle cx="14" cy="14" r="7" stroke="black" strokeWidth="2.4" />
      <path d="M14 7a7 7 0 0 0 0 14z" fill="black" />
      <path d="M19.2 19.2 25 25" stroke="black" strokeWidth="2.6" strokeLinecap="round" />
    </svg>
  );
}
