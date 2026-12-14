// 화면 맨 위 남색 머리 줄 (모든 화면 공통)
// 1. 왼쪽: 로고(스캔 아이콘) + 서비스 이름(lib/brand.ts) + 부제 → 누르면 첫 화면으로
// 2. 오른쪽: 메뉴 (검사 기록 / 작동 방식 / 정확도) + 파란 [사진 검사하기] 버튼
//    → 작동 방식·정확도는 첫 화면 아래 구역으로 스크롤 (onNav 가 처리)
//    → [사진 검사하기] 는 메뉴가 아니라 행동 버튼 → 첫 화면(검사 패널이 이미 보임)·리포트(위 카드에 [다른 사진 검사] 가 있음)에서는 숨김 (cta = false)
//    → 좁은 화면(md 미만)은 ☰ 버튼으로 접고, 누르면 머리 줄 아래로 메뉴가 펼쳐짐 (메뉴를 고르거나 다시 누르면 닫힘)
// 3. 검사번호 찾기는 머리 줄에 두지 않음 → 검사 기록 화면 위쪽과 첫 화면 검사 패널의 탭에 있음
// 4. 서버 상태는 로고 옆 작은 점 (초록 실제 판별 / 노랑 시험용 Mock / 빨강 연결 안 됨), 마우스를 올리면 설명
"use client";

import { Menu, ScanEye, Upload, X } from "lucide-react";
import { useState } from "react";
import { APP_NAME, APP_SUB } from "@/lib/brand";
import { useHealth } from "@/lib/useHealth";

export type NavTarget = "home" | "history" | "how" | "accuracy";

const MENU: { id: NavTarget; label: string }[] = [
  { id: "history", label: "검사 기록" },
  { id: "how", label: "작동 방식" },
  { id: "accuracy", label: "정확도" },
];

const FOCUS = "outline-none focus-visible:ring-2 focus-visible:ring-sky/60";

export function Header({ active, cta = true, onNav }: { active?: NavTarget; cta?: boolean; onNav: (t: NavTarget) => void }) {
  const [open, setOpen] = useState(false);
  const go = (t: NavTarget) => {
    setOpen(false);
    onNav(t);
  };
  return (
    <header className="relative z-30 bg-navy text-white">
      <div className="mx-auto flex h-16 max-w-6xl items-center gap-4 px-5 md:h-[76px]">
        <button type="button" onClick={() => go("home")} aria-label={`${APP_NAME} 첫 화면으로`} className={`flex shrink-0 items-center gap-2.5 rounded-card ${FOCUS}`}>
          <ScanEye size={28} strokeWidth={2.4} className="text-sky" aria-hidden="true" />
          <span className="text-[22px] font-extrabold tracking-tight md:text-[24px]">{APP_NAME}</span>
          <span className="hidden text-[14px] text-white/60 sm:inline">{APP_SUB}</span>
        </button>
        <ServerDot />

        <nav aria-label="메뉴" className="ml-auto hidden items-center gap-2 md:flex">
          {MENU.map((m) => (
            <button
              key={m.id}
              onClick={() => go(m.id)}
              aria-current={active === m.id ? "page" : undefined}
              className={`h-9 shrink-0 rounded-card px-3 text-[15px] transition-colors ${FOCUS} ${
                active === m.id ? "font-semibold text-white" : "text-white/70 hover:text-white"
              }`}
            >
              {m.label}
            </button>
          ))}
          {cta && (
            <button
              onClick={() => go("home")}
              className="ml-2 flex h-10 shrink-0 items-center gap-1.5 rounded-[10px] bg-brand px-4 text-[15px] font-semibold text-white outline-none hover:bg-brand/90 focus-visible:ring-2 focus-visible:ring-sky/60"
            >
              <Upload size={16} /> 사진 검사하기
            </button>
          )}
        </nav>

        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          aria-expanded={open}
          aria-controls="mobile-menu"
          aria-label={open ? "메뉴 닫기" : "메뉴 열기"}
          className={`ml-auto flex size-10 items-center justify-center rounded-card text-white/80 hover:text-white md:hidden ${FOCUS}`}
        >
          {open ? <X size={24} /> : <Menu size={24} />}
        </button>
      </div>

      {open && (
        <nav id="mobile-menu" aria-label="메뉴" className="absolute inset-x-0 top-full border-t border-white/10 bg-navy px-3 pb-3 shadow-[0_12px_30px_rgba(0,0,0,0.25)] md:hidden">
          {cta && (
            <button
              onClick={() => go("home")}
              className="mb-1 mt-3 flex h-12 w-full items-center justify-center gap-2 rounded-[10px] bg-brand text-[17px] font-semibold text-white outline-none focus-visible:ring-2 focus-visible:ring-sky/60"
            >
              <Upload size={18} /> 사진 검사하기
            </button>
          )}
          {MENU.map((m) => (
            <button
              key={m.id}
              onClick={() => go(m.id)}
              aria-current={active === m.id ? "page" : undefined}
              className={`flex h-12 w-full items-center rounded-card px-3 text-left text-[17px] ${FOCUS} ${
                active === m.id ? "font-semibold text-white" : "text-white/80 hover:bg-white/5"
              }`}
            >
              {m.label}
            </button>
          ))}
        </nav>
      )}
    </header>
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
