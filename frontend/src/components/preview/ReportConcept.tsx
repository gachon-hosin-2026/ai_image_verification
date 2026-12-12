// 시안 1. 감정서 — 밝은 종이 위에 전문가가 써 준 보고서처럼 (임시)
"use client";

import { Loader2, Upload } from "lucide-react";
import { motion } from "motion/react";
import { useState } from "react";
import type { AnalysisResult } from "@/lib/types";
import type { ConceptProps } from "./PreviewShell";
import { NOTICE, docNo, photoViews, plain, today } from "./common";

const SERIF = { fontFamily: '"Noto Serif KR", "Nanum Myeongjo", Batang, "바탕", serif' };
const INK = "#1d1b18";

export function ReportConcept({ result, loading, error, onPick, onReset }: ConceptProps) {
  return (
    <div className="min-h-screen px-4 pb-28 pt-10" style={{ background: "#e9e5dc", color: INK, colorScheme: "light" }}>
      <header className="mx-auto flex max-w-3xl items-center justify-between">
        <button onClick={onReset} className="text-[15px] font-semibold tracking-tight" style={SERIF}>
          사진 감정소
        </button>
        <span className="text-[13px] opacity-60">AI 생성 사진 판별 · 참고용</span>
      </header>

      <main className="mx-auto mt-6 max-w-3xl rounded-[6px] bg-[#fbfaf6] shadow-[0_1px_0_rgba(0,0,0,0.04),0_12px_40px_rgba(60,50,30,0.12)]">
        {result ? <Report r={result} onPick={onPick} /> : <Empty loading={loading} error={error} onPick={onPick} />}
      </main>
    </div>
  );
}

function Empty({ loading, error, onPick }: { loading: boolean; error: string | null; onPick: () => void }) {
  return (
    <div className="px-8 py-14 text-center md:px-14">
      <p className="text-[13px] tracking-[0.3em] opacity-50">PHOTO APPRAISAL</p>
      <h1 className="mt-3 text-[30px] font-bold" style={SERIF}>
        사진 감정 의뢰
      </h1>
      <p className="mx-auto mt-3 max-w-md text-[15px] leading-relaxed opacity-70">
        감정할 사진을 올려 주세요. 실제로 찍은 사진인지, AI로 만든 사진인지 근거와 함께 감정서로 알려 드려요.
      </p>
      <button
        onClick={onPick}
        disabled={loading}
        className="mx-auto mt-8 flex h-44 w-full max-w-md flex-col items-center justify-center gap-3 rounded-[4px] border-2 border-dashed border-[#1d1b18]/25 text-[15px] transition-colors hover:bg-black/[0.03]"
      >
        {loading ? <Loader2 className="animate-spin" /> : <Upload />}
        {loading ? "감정하고 있어요…" : "사진 고르기"}
      </button>
      {error && <p className="mt-4 text-[14px] text-red-700">{error}</p>}
    </div>
  );
}

function Report({ r, onPick }: { r: AnalysisResult; onPick: () => void }) {
  const p = plain(r);
  const views = photoViews(r);
  const [view, setView] = useState(views[0]);
  const [more, setMore] = useState(false);

  return (
    <motion.div key={r.analysis_id} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} className="px-6 py-8 md:px-12 md:py-12">
      {/* 머리 */}
      <div className="flex items-end justify-between border-b-2 pb-4" style={{ borderColor: INK }}>
        <h1 className="text-[28px] font-bold tracking-[0.15em]" style={SERIF}>
          사진 감정서
        </h1>
        <div className="text-right text-[12px] leading-relaxed opacity-60">
          <p>No. {docNo(r)}</p>
          <p>{today()}</p>
        </div>
      </div>

      <div className="mt-8 grid gap-8 md:grid-cols-[1fr_1.1fr]">
        {/* 사진 */}
        <div>
          <div className="overflow-hidden rounded-[3px] bg-[#efece4] p-2 ring-1 ring-black/10">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={view.url} alt={view.label} className="mx-auto max-h-[340px] w-full object-contain" />
          </div>
          <div className="mt-2 flex flex-wrap gap-1">
            {views.map((v) => (
              <button
                key={v.id}
                onClick={() => setView(v)}
                className={`rounded-[3px] px-2.5 py-1 text-[13px] ${view.id === v.id ? "bg-[#1d1b18] text-white" : "bg-black/[0.05] hover:bg-black/10"}`}
              >
                {v.label}
              </button>
            ))}
          </div>
          <p className="mt-2 text-[13px] leading-relaxed opacity-60">{view.desc}</p>
        </div>

        {/* 판정 */}
        <div className="relative">
          <Label n="1" text="감정 결과" />
          <p className="mt-3 text-[24px] font-bold leading-snug" style={SERIF}>
            {p.title}
          </p>
          <p className="mt-1.5 text-[15px] opacity-70">{p.sub}</p>

          {/* 도장 */}
          <motion.div
            initial={{ scale: 1.6, opacity: 0, rotate: -24 }}
            animate={{ scale: 1, opacity: 0.9, rotate: -12 }}
            transition={{ delay: 0.25, type: "spring", stiffness: 300, damping: 18 }}
            className="absolute -top-2 right-0 flex size-[84px] flex-col items-center justify-center rounded-full border-[3px] text-center"
            style={{ borderColor: p.color, color: p.color, ...SERIF }}
            aria-hidden="true"
          >
            <span className="text-[22px] font-black leading-none">{p.short}</span>
            <span className="mt-1 text-[10px] font-bold">{p.score}점</span>
          </motion.div>

          <Scale score={p.score} />
        </div>
      </div>

      {/* 근거 · 권고 */}
      <div className="mt-10 grid gap-8 md:grid-cols-2">
        <div>
          <Label n="2" text="판단 근거" />
          <ol className="mt-3 flex flex-col gap-2.5">
            {p.reasons.map((t, i) => (
              <li key={t} className="flex gap-2.5 text-[15px] leading-relaxed">
                <span className="font-semibold opacity-50">{i + 1}.</span>
                <span>{t}</span>
              </li>
            ))}
          </ol>
        </div>
        <div>
          <Label n="3" text="권하는 확인 방법" />
          <ol className="mt-3 flex flex-col gap-2.5">
            {p.todo.map((t, i) => (
              <li key={t} className="flex gap-2.5 text-[15px] leading-relaxed">
                <span className="font-semibold opacity-50">{i + 1}.</span>
                <span>{t}</span>
              </li>
            ))}
          </ol>
        </div>
      </div>

      {/* 세부 수치 */}
      <button onClick={() => setMore((m) => !m)} className="mt-10 text-[14px] underline underline-offset-4 opacity-70 hover:opacity-100">
        {more ? "점수 계산 접기" : "점수 계산 보기"}
      </button>
      {more && (
        <table className="mt-3 w-full text-[14px]">
          <tbody>
            {r.breakdown.map((b) => (
              <tr key={b.factor} className="border-t border-black/10">
                <td className="py-2 pr-3">{b.factor}</td>
                <td className="py-2 pr-3 text-right font-mono">{b.delta > 0 ? `+${b.delta}` : b.delta}</td>
                <td className="py-2 text-[13px] opacity-60">{b.detail}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      {/* 꼬리 */}
      <div className="mt-10 flex flex-col gap-4 border-t pt-5 md:flex-row md:items-center md:justify-between" style={{ borderColor: `${INK}33` }}>
        <p className="text-[13px] leading-relaxed opacity-60">{NOTICE}</p>
        <button onClick={onPick} className="shrink-0 rounded-[4px] bg-[#1d1b18] px-4 py-2.5 text-[14px] font-medium text-white">
          다른 사진 감정하기
        </button>
      </div>
    </motion.div>
  );
}

function Label({ n, text }: { n: string; text: string }) {
  return (
    <p className="flex items-center gap-2 text-[13px] font-semibold tracking-wide opacity-60">
      <span className="flex size-5 items-center justify-center rounded-full border border-current text-[11px]">{n}</span>
      {text}
    </p>
  );
}

// 점수 눈금 (0 AI ~ 100 실제)
function Scale({ score }: { score: number }) {
  return (
    <div className="mt-8" role="img" aria-label={`100점 만점에 ${score}점, 높을수록 실제 사진에 가까움`}>
      <div className="relative h-8">
        <div className="absolute inset-x-0 top-1/2 h-px bg-[#1d1b18]/40" />
        {[0, 30, 55, 80, 100].map((t) => (
          <span key={t} className="absolute top-1/2 h-2.5 w-px -translate-y-1/2 bg-[#1d1b18]/40" style={{ left: `${t}%` }} />
        ))}
        <motion.span
          initial={{ left: "0%" }}
          animate={{ left: `${score}%` }}
          transition={{ duration: 0.9, ease: [0.16, 1, 0.3, 1] }}
          className="absolute top-1/2 size-3.5 -translate-x-1/2 -translate-y-1/2 rotate-45 bg-[#1d1b18]"
        />
      </div>
      <div className="flex justify-between text-[12px] opacity-60">
        <span>0 · AI로 만든 쪽</span>
        <span>실제 사진 쪽 · 100</span>
      </div>
    </div>
  );
}
