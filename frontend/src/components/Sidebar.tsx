// 왼쪽 열 (위: 홈 상자 / 아래: 메뉴·등급 안내·접근 키·서버 상태 패널) — 넓은 화면에서만 보임
// 1. 홈 상자(로고 + 가제)를 누르면 onHome → 처음 '분석하기' 1단계로
// 2. 메뉴를 누르면 Home 의 view 값이 바뀜 → 가운데 패널 내용이 바뀜
// 3. 서버 연결 상태와 Mock/Production 모드는 lib/useHealth.ts 에서 받아 표시 (Home 과 같은 값을 공유)
// 4. 왼쪽 열 전체가 화면 높이 안에서 고정(sticky) → 메뉴 패널이 남은 높이를 차지하고 넘치면 패널 안에서 스크롤, 아래쪽 접근 키·서버 상태가 잘리지 않음
// 5. 모드 배지: Mock 이면 노란 "MOCK", 실제 모드면 초록 "실제 모드" → 시연 때 지금 점수가 진짜인지 바로 보임
"use client";

import { Clock3, ScanSearch, BookOpen } from "lucide-react";
import { API_BASE } from "@/lib/api";
import { APP_NAME } from "@/lib/brand";
import { GRADE_INFO } from "@/lib/grade";
import type { Grade } from "@/lib/types";
import { useHealth } from "@/lib/useHealth";
import { AccessKeyBox } from "./AccessKeyBox";
import { HomeBox } from "./HomeButton";
import { NewBadge } from "./ui";

export type View = "analyze" | "history" | "guide";

const MENU: { id: View; label: string; icon: typeof ScanSearch; badge?: string }[] = [
  { id: "analyze", label: "분석하기", icon: ScanSearch },
  { id: "history", label: "분석 기록", icon: Clock3 },
  { id: "guide", label: "점수 읽는 법", icon: BookOpen, badge: "new" },
];

export function Sidebar({
  view,
  onChange,
  onHome,
  historyCount,
}: {
  view: View;
  onChange: (v: View) => void;
  onHome: () => void;
  historyCount: number;
}) {
  const { health, offline } = useHealth();

  return (
    <div className="sticky top-4 hidden h-[calc(100vh-2rem)] w-[220px] shrink-0 flex-col gap-4 self-start lg:flex">
      <HomeBox onHome={onHome} />

      <aside aria-label={`${APP_NAME} 메뉴`} className="flex min-h-0 flex-1 flex-col overflow-y-auto rounded-panel bg-panel p-4">
        {/* 메뉴 */}
        <p className="px-1 text-xs text-muted">메뉴</p>
        <nav className="mt-2 flex flex-col gap-0.5">
          {MENU.map(({ id, label, icon: Icon, badge }) => (
            <button
              key={id}
              onClick={() => onChange(id)}
              className={`flex h-8 items-center gap-2 rounded-card px-2 text-left text-[13px] outline-none transition-colors focus-visible:ring-2 focus-visible:ring-white/40 ${
                view === id ? "bg-white/[0.06] text-text" : "text-muted hover:text-text"
              }`}
            >
              <Icon size={15} strokeWidth={1.8} />
              <span className="flex-1">{label}</span>
              {id === "history" && historyCount > 0 && <span className="font-mono text-[11px] text-faint">{historyCount}</span>}
              {badge && <NewBadge text={badge} />}
            </button>
          ))}
        </nav>

        {/* 등급 범례 */}
        <p className="mt-8 px-1 text-xs text-muted">등급 기준</p>
        <ul className="mt-2 flex flex-col gap-1.5 px-1">
          {(Object.keys(GRADE_INFO) as Grade[]).map((g) => (
            <li key={g} className="flex items-center gap-2 text-[12px]">
              <span className="size-2 rounded-full" style={{ background: GRADE_INFO[g].color }} />
              <span className="flex-1 text-muted">{GRADE_INFO[g].label}</span>
              <span className="font-mono text-[11px] text-faint">{GRADE_INFO[g].range}</span>
            </li>
          ))}
        </ul>

        {/* 접근 키 + 서버 상태 */}
        <div className="mt-auto pt-6">
          <AccessKeyBox />
        </div>
        <div className="mt-2 rounded-stage bg-inset p-3">
          <div className="flex items-center gap-2 text-[12px]">
            <span className="relative flex size-2">
              {!offline && health && <span className="absolute inline-flex size-full animate-ping rounded-full bg-safe opacity-60" />}
              <span className={`relative inline-flex size-2 rounded-full ${offline ? "bg-danger" : health ? "bg-safe" : "bg-faint"}`} />
            </span>
            <span className="font-medium">{offline ? "서버 연결 안 됨" : health ? "서버 연결됨" : "확인 중…"}</span>
            {health?.mode === "mock" && !offline && (
              <span className="ml-auto rounded-full bg-caution/15 px-1.5 font-mono text-[10px] text-caution">MOCK</span>
            )}
            {health?.mode === "production" && !offline && (
              <span className="ml-auto rounded-full bg-safe/15 px-1.5 text-[10px] text-safe">실제 모드</span>
            )}
          </div>
          <p className="mt-1.5 truncate font-mono text-[10px] text-faint" title={API_BASE || "같은 주소 (프록시)"}>
            {API_BASE ? API_BASE.replace(/^https?:\/\//, "") : "같은 주소 (프록시)"}
          </p>
        </div>
      </aside>
    </div>
  );
}
