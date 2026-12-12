// 화면 맨 위 남색 머리 줄
// 1. 왼쪽: 로고(스캔 아이콘) + 서비스 이름(lib/brand.ts) + 부제 → 누르면 첫 화면으로
// 2. 첫 화면·기록 화면(variant="home"): 오른쪽에 메뉴 (검사하기 / 검사 기록 / 작동 방식 / 정확도)
//    → 작동 방식·정확도는 첫 화면 아래 구역으로 스크롤 (onNav 가 처리)
// 3. 리포트 화면(variant="report"): 같은 메뉴 + 넓은 화면(lg 이상)에서는 검사번호 입력칸도 → Enter 로 그 검사번호의 리포트를 엶
//    → 좁은 화면은 메뉴만 (검사번호 찾기는 첫 화면 검사 패널의 탭으로)
// 4. 서버 상태는 로고 옆 작은 점 (초록 실제 판별 / 노랑 시험용 Mock / 빨강 연결 안 됨), 마우스를 올리면 설명
"use client";

import { ScanEye } from "lucide-react";
import { useState } from "react";
import { APP_NAME, APP_SUB } from "@/lib/brand";
import { useHealth } from "@/lib/useHealth";

export type NavTarget = "home" | "history" | "how" | "accuracy";

const MENU: { id: NavTarget; label: string }[] = [
  { id: "home", label: "검사하기" },
  { id: "history", label: "검사 기록" },
  { id: "how", label: "작동 방식" },
  { id: "accuracy", label: "정확도" },
];

const FOCUS = "outline-none focus-visible:ring-2 focus-visible:ring-sky/60";

export function Header({
  variant,
  active,
  onNav,
  onLookup,
}: {
  variant: "home" | "report";
  active?: NavTarget;
  onNav: (t: NavTarget) => void;
  onLookup: (id: string) => void;
}) {
  return (
    <header className="bg-navy text-white">
      <div className="mx-auto flex h-16 max-w-6xl items-center gap-4 px-5 md:h-[76px]">
        <button type="button" onClick={() => onNav("home")} aria-label={`${APP_NAME} 첫 화면으로`} className={`flex shrink-0 items-center gap-2.5 rounded-card ${FOCUS}`}>
          <ScanEye size={28} strokeWidth={2.4} className="text-sky" aria-hidden="true" />
          <span className="text-[24px] font-extrabold tracking-tight">{APP_NAME}</span>
          <span className="hidden text-[14px] text-white/60 sm:inline">{APP_SUB}</span>
        </button>
        <ServerDot />

        <nav aria-label="메뉴" className="ml-auto flex items-center gap-0.5 overflow-x-auto md:gap-2">
          {MENU.map((m) => (
            <button
              key={m.id}
              onClick={() => onNav(m.id)}
              aria-current={active === m.id ? "page" : undefined}
              className={`h-9 shrink-0 rounded-card px-2.5 text-[14px] transition-colors md:px-3 md:text-[15px] ${FOCUS} ${
                active === m.id ? "text-white" : "text-white/70 hover:text-white"
              }`}
            >
              {m.label}
            </button>
          ))}
        </nav>
        {variant === "report" && <LookupBox onLookup={onLookup} />}
      </div>
    </header>
  );
}

// 리포트 화면 머리 줄의 검사번호 입력칸
function LookupBox({ onLookup }: { onLookup: (id: string) => void }) {
  const [value, setValue] = useState("");
  return (
    <form
      className="hidden min-w-0 items-center gap-3 lg:flex"
      onSubmit={(e) => {
        e.preventDefault();
        if (value.trim()) onLookup(value.trim());
      }}
    >
      <label htmlFor="lookup" className="hidden shrink-0 text-[14px] text-white/70 sm:block">
        검사번호
      </label>
      <input
        id="lookup"
        value={value}
        onChange={(e) => setValue(e.target.value)}
        placeholder="검사번호로 찾기"
        className="h-10 w-40 min-w-0 rounded-card border border-white/15 bg-white/[0.04] px-3 font-mono text-[13px] text-white outline-none placeholder:font-sans placeholder:text-white/40 focus:border-sky/60 xl:w-64"
      />
    </form>
  );
}

// 서버 상태 점
function ServerDot() {
  const { health, offline } = useHealth();
  const s = offline
    ? { c: "bg-danger", t: "서버 연결 안 됨" }
    : !health
      ? { c: "bg-white/30", t: "서버 확인 중" }
      : health.mode === "mock"
        ? { c: "bg-amber-400", t: "서버 연결됨 · 시험용 임시 결과(Mock)" }
        : { c: "bg-emerald-400", t: "서버 연결됨 · 실제 판별" };
  return (
    <span title={s.t} role="img" aria-label={s.t} className="flex size-4 shrink-0 items-center justify-center">
      <span className={`size-2 rounded-full ${s.c}`} />
    </span>
  );
}
