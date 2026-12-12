// 검사 기록 화면 (이 브라우저에서 검사한 결과 목록)
// 1. 맨 위: 검사번호로 찾기 (다른 브라우저·다른 사람이 검사한 결과도 검사번호만 있으면 서버에서 불러옴, 접근 키 필요)
// 2. 등급 버튼으로 걸러보기 (전체 / 안전 / 주의 / 경고 / 위험) → 리포트·결과 이미지와 같은 등급 이름
// 3. 카드: 사진 + 점수·등급 알약 → 파일 이름(또는 링크) · 검사 시각 · 입수 경로 → [결과 다시 보기] (서버에 다시 묻지 않음)
// 4. 그 기록을 만든 때의 모드가 Mock 이면(모드 없는 예전 기록 포함) 점수·등급을 회색 + "(임시)" → 리포트 화면과 같은 규칙
//    → 지금 서버가 실제 모드여도 Mock 때 기록이 진짜 판정처럼 보이지 않음 (lib/history.ts 의 recordMock)
"use client";

import { ArrowRight, Search } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useState } from "react";
import { UUID, assetUrl } from "@/lib/api";
import { GRADE_INFO } from "@/lib/grade";
import { recordMock, type HistoryItem } from "@/lib/history";
import { findSource } from "@/lib/sources";
import type { Grade } from "@/lib/types";

const FILTERS: { id: "ALL" | Grade; label: string }[] = [
  { id: "ALL", label: "전체" },
  { id: "SAFE_LIKELY_REAL", label: GRADE_INFO.SAFE_LIKELY_REAL.short },
  { id: "CAUTION_EDITED_OR_RECOMPRESSED", label: GRADE_INFO.CAUTION_EDITED_OR_RECOMPRESSED.short },
  { id: "WARNING_AI_SUSPECTED", label: GRADE_INFO.WARNING_AI_SUSPECTED.short },
  { id: "DANGER_HIGHLY_LIKELY_AI", label: GRADE_INFO.DANGER_HIGHLY_LIKELY_AI.short },
];

// 카드 아래 작은 글씨 ("2026. 11. 28. 오후 3:00 · 카카오톡")
// 1. 예전 기록처럼 출처가 없으면 시각만 보여줌 → 예전 저장 데이터도 깨지지 않음
function historySub(h: HistoryItem): string {
  const when = new Date(h.at).toLocaleString("ko-KR");
  const src = findSource(h.source_type);
  return src ? `${when} · ${src.short}` : when;
}

export function HistoryView({
  items,
  onOpen,
  onClear,
  onLookup,
}: {
  items: HistoryItem[];
  onOpen: (h: HistoryItem) => void;
  onClear: () => void;
  onLookup: (id: string) => void;
}) {
  const [filter, setFilter] = useState<"ALL" | Grade>("ALL");
  const shown = filter === "ALL" ? items : items.filter((h) => h.result.grade === filter);

  return (
    <>
      <LookupBox onLookup={onLookup} />

      <div className="mt-10 flex flex-wrap items-center gap-2">
        {FILTERS.map((f) => (
          <button
            key={f.id}
            type="button"
            onClick={() => setFilter(f.id)}
            aria-pressed={filter === f.id}
            className={`h-10 shrink-0 rounded-full px-4 text-[15px] outline-none transition-colors focus-visible:ring-2 focus-visible:ring-brand/40 ${
              filter === f.id ? "bg-brand-soft font-semibold text-brand ring-2 ring-brand" : "bg-white text-text/80 ring-1 ring-line hover:bg-inset hover:text-text"
            }`}
          >
            {f.label}
          </button>
        ))}
        {items.length > 0 && (
          <button onClick={onClear} className="ml-auto h-10 shrink-0 rounded-card px-2 text-[14px] text-muted transition-colors hover:text-danger">
            기록 지우기
          </button>
        )}
      </div>

      {shown.length === 0 ? (
        <div className="mt-5 flex h-[260px] items-center justify-center rounded-[16px] border border-line bg-white text-[16px] text-muted">
          {items.length === 0 ? "아직 검사한 사진이 없어요" : "이 등급의 기록이 없어요"}
        </div>
      ) : (
        <ul className="mt-5 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          <AnimatePresence mode="popLayout">
            {shown.map((h) => {
              const g = GRADE_INFO[h.result.grade];
              const mock = recordMock(h);
              const color = mock ? "var(--color-faint)" : g.color;
              return (
                <motion.li
                  key={h.result.analysis_id}
                  layout
                  initial={{ opacity: 0, y: 12 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, scale: 0.97 }}
                  className="flex min-w-0 flex-col overflow-hidden rounded-[16px] border border-line bg-white"
                >
                  <button type="button" onClick={() => onOpen(h)} className="group relative block aspect-[4/3] overflow-hidden bg-navy outline-none" aria-label={`${h.source} 결과 보기`}>
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img src={assetUrl(h.result.visual_artifacts.original_url)} alt="" className="size-full object-cover transition-transform duration-300 group-hover:scale-[1.03]" />
                    <span className="absolute left-3 top-3 inline-flex h-9 items-center gap-2 rounded-full bg-white px-3.5 shadow" style={{ color }}>
                      <span className="font-mono text-[17px] font-bold">{h.result.authenticity_score}</span>
                      <span className="text-[14px] font-semibold">
                        {mock ? "임시" : g.short}
                      </span>
                    </span>
                  </button>
                  <div className="flex flex-1 flex-col p-4">
                    <p className="truncate text-[16px] font-semibold">{h.source}</p>
                    <p className="mt-1 text-[13px] text-muted">{historySub(h)}</p>
                    <button
                      type="button"
                      onClick={() => onOpen(h)}
                      className="mt-4 flex h-11 items-center justify-center gap-1.5 rounded-[10px] border border-line text-[15px] font-medium outline-none hover:bg-inset focus-visible:ring-2 focus-visible:ring-brand/30"
                    >
                      결과 다시 보기 <ArrowRight size={16} />
                    </button>
                  </div>
                </motion.li>
              );
            })}
          </AnimatePresence>
        </ul>
      )}
    </>
  );
}

// 검사번호로 찾기 (검사 기록 화면 맨 위)
// 1. 검사번호(UUID) 형식이 아니면 보내지 않고 안내만 → 서버 404·422 를 받기 전에 바로 알려줌
function LookupBox({ onLookup }: { onLookup: (id: string) => void }) {
  const [value, setValue] = useState("");
  const [bad, setBad] = useState(false);
  return (
    <form
      className="mt-8 rounded-[16px] border border-line bg-white p-5 md:p-6"
      onSubmit={(e) => {
        e.preventDefault();
        const v = value.trim().toLowerCase();
        if (!v) return;
        if (!UUID.test(v)) return setBad(true);
        onLookup(v);
      }}
    >
      <label htmlFor="lookup" className="text-[17px] font-bold md:text-[18px]">
        검사번호로 찾기
      </label>
      <p className="mt-1 text-[14px] text-muted md:text-[15px]">리포트에 적힌 검사번호를 넣으면 이 브라우저에 기록이 없어도 결과를 다시 볼 수 있어요.</p>
      <div className="mt-4 flex flex-col gap-2 sm:flex-row">
        <div className="relative min-w-0 flex-1">
          <Search size={18} className="pointer-events-none absolute left-4 top-1/2 -translate-y-1/2 text-faint" aria-hidden="true" />
          <input
            id="lookup"
            value={value}
            onChange={(e) => {
              setValue(e.target.value);
              setBad(false);
            }}
            placeholder="예: 4640f9df-0beb-4e6b-81dc-4b4e4e6d80c6"
            aria-invalid={bad}
            className="h-12 w-full rounded-[10px] border border-line bg-white pl-11 pr-4 font-mono text-[14px] outline-none placeholder:font-sans placeholder:text-faint focus:border-brand"
          />
        </div>
        <button type="submit" className="flex h-12 shrink-0 items-center justify-center gap-1.5 rounded-[10px] bg-brand px-6 text-[16px] font-semibold text-white outline-none focus-visible:ring-4 focus-visible:ring-brand/30">
          찾기 <ArrowRight size={17} />
        </button>
      </div>
      {bad && <p className="mt-2 text-[14px] text-danger">검사번호 형식이 아니에요. 리포트의 검사번호를 그대로 붙여넣어 주세요.</p>}
    </form>
  );
}
