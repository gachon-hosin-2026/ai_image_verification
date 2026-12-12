// 시안 3. 신호등 — 결과가 나오면 화면 전체가 등급 색으로 바뀌고 결론 한 줄만 크게 (임시)
// 1. 이유·사진·해 볼 일은 [왜 그런지 보기] 를 눌러야 아래로 펼쳐짐
"use client";

import { ChevronDown, ImagePlus, Loader2 } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useState } from "react";
import type { AnalysisResult } from "@/lib/types";
import type { ConceptProps } from "./PreviewShell";
import { NOTICE, photoViews, plain } from "./common";

export function SignalConcept({ result, loading, error, onPick }: ConceptProps) {
  const color = result ? plain(result).color : "#18181b";
  return (
    <motion.div
      className="min-h-screen text-white"
      animate={{ background: result ? `color-mix(in srgb, ${color} 78%, black)` : "#0b0b0c" }}
      transition={{ duration: 0.6 }}
    >
      {result ? <Result key={result.analysis_id} r={result} onPick={onPick} /> : <Empty loading={loading} error={error} onPick={onPick} />}
    </motion.div>
  );
}

function Empty({ loading, error, onPick }: { loading: boolean; error: string | null; onPick: () => void }) {
  return (
    <div className="flex min-h-screen flex-col items-center justify-center px-6 pb-20 text-center">
      <h1 className="text-[34px] font-bold leading-tight md:text-[44px]">이 사진, AI가 만들었을까?</h1>
      <p className="mt-3 text-[17px] text-white/60">사진 한 장이면 색으로 바로 알려 드려요.</p>
      <button
        onClick={onPick}
        disabled={loading}
        className="mt-10 flex size-40 flex-col items-center justify-center gap-2 rounded-full bg-white text-[17px] font-semibold text-black shadow-[0_0_0_12px_rgba(255,255,255,0.08)] transition-transform hover:scale-105"
      >
        {loading ? <Loader2 size={30} className="animate-spin" /> : <ImagePlus size={30} />}
        {loading ? "확인 중" : "사진 고르기"}
      </button>
      {error && <p className="mt-6 text-[15px] text-red-300">{error}</p>}
    </div>
  );
}

function Result({ r, onPick }: { r: AnalysisResult; onPick: () => void }) {
  const p = plain(r);
  const Icon = p.icon;
  const views = photoViews(r);
  const [open, setOpen] = useState(false);
  const [view, setView] = useState(views[0]);

  return (
    <div className="mx-auto max-w-2xl px-6 pb-32">
      {/* 결론 */}
      <div className="flex min-h-[88vh] flex-col items-center justify-center text-center">
        <motion.span initial={{ scale: 0.5, opacity: 0 }} animate={{ scale: 1, opacity: 1 }} transition={{ type: "spring", stiffness: 220, damping: 16 }}>
          <Icon size={88} strokeWidth={1.6} aria-hidden="true" />
        </motion.span>
        <motion.h1 initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.15 }} className="mt-6 text-[32px] font-bold leading-tight md:text-[44px]">
          {p.title}
        </motion.h1>
        <motion.p initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.3 }} className="mt-4 text-[20px] text-white/80">
          <span className="text-[40px] font-bold text-white">{p.score}</span> / 100점
        </motion.p>
        <p className="mt-2 text-[15px] text-white/70">점수가 높을수록 실제 사진에 가까워요</p>
        <span className="mt-5 rounded-full bg-black/25 px-3 py-1 text-[13px] text-white/85">참고용 결과예요 · 단정하지 마세요</span>

        <div className="mt-10 flex flex-wrap justify-center gap-2">
          <button onClick={() => setOpen((o) => !o)} aria-expanded={open} className="flex h-12 items-center gap-2 rounded-full bg-white px-6 text-[16px] font-semibold text-black">
            왜 그런지 보기 <ChevronDown size={18} className={`transition-transform ${open ? "rotate-180" : ""}`} />
          </button>
          <button onClick={onPick} className="h-12 rounded-full bg-black/25 px-6 text-[16px] font-medium">
            다른 사진
          </button>
        </div>
      </div>

      {/* 펼침: 이유 · 사진 · 해 볼 일 */}
      <AnimatePresence>
        {open && (
          <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} className="flex flex-col gap-3">
            <Box title="이렇게 판단했어요" items={p.reasons} />
            <div className="rounded-[20px] bg-black/25 p-4">
              <p className="text-[16px] font-semibold">사진으로 확인하기</p>
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={view.url} alt={view.label} className="mt-3 max-h-[360px] w-full rounded-[12px] bg-black/30 object-contain" />
              <div className="mt-3 flex flex-wrap gap-1.5">
                {views.map((v) => (
                  <button key={v.id} onClick={() => setView(v)} className={`rounded-full px-3 py-1.5 text-[14px] ${view.id === v.id ? "bg-white text-black" : "bg-white/10"}`}>
                    {v.label}
                  </button>
                ))}
              </div>
              <p className="mt-2 text-[14px] text-white/70">{view.desc}</p>
            </div>
            <Box title="이렇게 해 보세요" items={[...p.todo, NOTICE]} />
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

function Box({ title, items }: { title: string; items: string[] }) {
  return (
    <div className="rounded-[20px] bg-black/25 p-5">
      <p className="text-[16px] font-semibold">{title}</p>
      <ul className="mt-2.5 flex flex-col gap-2">
        {items.map((t) => (
          <li key={t} className="text-[16px] leading-relaxed text-white/85">
            · {t}
          </li>
        ))}
      </ul>
    </div>
  );
}
