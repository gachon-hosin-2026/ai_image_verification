// 시안 4. 탐정 — 감정서를 바탕으로 '사건 파일' 느낌 (임시)
// 1. 어두운 책상 위 누런 서류철 → 안에 수사 보고서, 증거 사진(테이프로 붙인 사진), 고무 도장
// 2. 말은 쉬운 말 그대로 두고 제목만 수사 말투 (수사 결론 / 찾은 단서 / 다음에 해 볼 수사)
"use client";

import { Loader2, Search } from "lucide-react";
import { motion } from "motion/react";
import { useState } from "react";
import type { AnalysisResult, Grade } from "@/lib/types";
import type { ConceptProps } from "./PreviewShell";
import { NOTICE, docNo, photoViews, plain, today } from "./common";

const SERIF = { fontFamily: '"Noto Serif KR", "Nanum Myeongjo", Batang, "바탕", serif' };
const TYPE = { fontFamily: '"Courier New", Courier, "Noto Serif KR", Batang, monospace' };
const INK = "#2a2118";
const PAPER = "#f6efdc";

// 도장 글자 (짧게)
const STAMP: Record<Grade, string> = {
  SAFE_LIKELY_REAL: "실제 사진",
  CAUTION_EDITED_OR_RECOMPRESSED: "판단 보류",
  WARNING_AI_SUSPECTED: "AI 의심",
  DANGER_HIGHLY_LIKELY_AI: "AI 유력",
};

export function DetectiveConcept({ result, loading, error, onPick, onReset }: ConceptProps) {
  return (
    <div
      className="min-h-screen px-3 pb-28 pt-8 md:px-4"
      style={{ background: "radial-gradient(ellipse at 50% 0%, #4a3b2c 0%, #2a221b 55%, #1a1511 100%)", color: INK, colorScheme: "light" }}
    >
      <header className="mx-auto flex max-w-3xl items-center justify-between text-[#e9dcc0]">
        <button onClick={onReset} className="flex items-center gap-2 text-[16px] font-bold tracking-tight" style={SERIF}>
          <Search size={18} strokeWidth={2.4} /> 사진 수사대
        </button>
        <span className="text-[12px] tracking-[0.2em] opacity-60" style={TYPE}>
          AI PHOTO INVESTIGATION
        </span>
      </header>

      {/* 서류철 */}
      <div className="relative mx-auto mt-8 max-w-3xl">
        <div className="absolute -top-6 left-6 h-8 w-44 rounded-t-[8px] bg-[#d6c08f] px-4 pt-1.5 text-[12px] font-bold tracking-wider" style={TYPE}>
          {result ? `사건 No.${docNo(result)}` : "수사 의뢰"}
        </div>
        <div className="rounded-[6px] bg-[#d6c08f] p-2.5 shadow-[0_20px_50px_rgba(0,0,0,0.5)] md:p-3.5">
          <main className="rounded-[3px] shadow-[0_1px_3px_rgba(0,0,0,0.25)]" style={{ background: PAPER }}>
            {result ? <CaseFile r={result} onPick={onPick} /> : <Empty loading={loading} error={error} onPick={onPick} />}
          </main>
        </div>
      </div>
    </div>
  );
}

function Empty({ loading, error, onPick }: { loading: boolean; error: string | null; onPick: () => void }) {
  return (
    <div className="px-8 py-14 text-center md:px-14">
      <p className="text-[12px] tracking-[0.35em] opacity-50" style={TYPE}>
        CASE OPEN
      </p>
      <h1 className="mt-3 text-[30px] font-bold" style={SERIF}>
        의심 가는 사진이 있나요?
      </h1>
      <p className="mx-auto mt-3 max-w-md text-[15px] leading-relaxed opacity-75">
        사진을 맡겨 주세요. 실제로 찍은 사진인지, AI로 만든 사진인지 단서를 찾아 수사 보고서로 알려 드려요.
      </p>
      <button
        onClick={onPick}
        disabled={loading}
        className="mx-auto mt-8 flex h-44 w-full max-w-md flex-col items-center justify-center gap-3 rounded-[4px] border-2 border-dashed text-[15px] font-medium transition-colors hover:bg-black/[0.04]"
        style={{ borderColor: `${INK}40` }}
      >
        {loading ? <Loader2 className="animate-spin" /> : <Search size={26} />}
        {loading ? "단서를 찾고 있어요…" : "증거 사진 맡기기"}
      </button>
      {error && <p className="mt-4 text-[14px] text-red-800">{error}</p>}
    </div>
  );
}

function CaseFile({ r, onPick }: { r: AnalysisResult; onPick: () => void }) {
  const p = plain(r);
  const views = photoViews(r);
  const [view, setView] = useState(views[0]);
  const [more, setMore] = useState(false);

  return (
    <motion.div key={r.analysis_id} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} className="px-6 py-8 md:px-11 md:py-11">
      {/* 머리 */}
      <div className="flex items-end justify-between border-b-2 border-dashed pb-4" style={{ borderColor: `${INK}66` }}>
        <div>
          <p className="text-[11px] tracking-[0.3em] opacity-55" style={TYPE}>
            INVESTIGATION REPORT
          </p>
          <h1 className="mt-1 text-[28px] font-bold tracking-[0.08em]" style={SERIF}>
            사진 수사 보고서
          </h1>
        </div>
        <div className="text-right text-[12px] leading-relaxed opacity-65" style={TYPE}>
          <p>사건 No.{docNo(r)}</p>
          <p>{today()}</p>
        </div>
      </div>

      <div className="mt-9 grid gap-9 md:grid-cols-[1fr_1.1fr]">
        {/* 증거 사진 */}
        <div>
          <div className="relative mx-auto w-fit max-w-full -rotate-[1.5deg] bg-white p-2.5 pb-9 shadow-[0_6px_16px_rgba(0,0,0,0.25)]">
            <span className="absolute -top-3 left-1/2 h-6 w-20 -translate-x-1/2 rotate-2 bg-[#efe3b8]/80 shadow-sm" aria-hidden="true" />
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={view.url} alt={view.label} className="max-h-[300px] w-full object-contain" />
            <p className="absolute bottom-2 left-3 text-[13px]" style={TYPE}>
              증거 {views.indexOf(view) + 1} · {view.label}
            </p>
          </div>
          <p className="mt-5 text-[12px] font-bold tracking-wider opacity-60">돋보기로 보기</p>
          <div className="mt-1.5 flex flex-wrap gap-1">
            {views.map((v) => (
              <button
                key={v.id}
                onClick={() => setView(v)}
                className={`rounded-[3px] px-2.5 py-1 text-[13px] ${view.id === v.id ? "text-[#f6efdc]" : "bg-black/[0.06] hover:bg-black/10"}`}
                style={view.id === v.id ? { background: INK } : undefined}
              >
                {v.label}
              </button>
            ))}
          </div>
          <p className="mt-2 text-[13px] leading-relaxed opacity-65">{view.desc}</p>
        </div>

        {/* 수사 결론 */}
        <div className="relative">
          <Label text="수사 결론" />
          <p className="mt-3 pr-24 text-[24px] font-bold leading-snug" style={SERIF}>
            {p.title}
          </p>
          <p className="mt-1.5 text-[15px] opacity-75">{p.sub}</p>

          {/* 고무 도장 */}
          <motion.div
            initial={{ scale: 1.8, opacity: 0, rotate: 4 }}
            animate={{ scale: 1, opacity: 0.88, rotate: -9 }}
            transition={{ delay: 0.3, type: "spring", stiffness: 320, damping: 17 }}
            className="absolute -top-1 right-0 rounded-[4px] border-[3px] px-2.5 py-1.5 text-center"
            style={{ borderColor: p.color, color: p.color, boxShadow: `inset 0 0 0 2px ${PAPER}, inset 0 0 0 4px ${p.color}`, ...SERIF }}
            aria-hidden="true"
          >
            <p className="whitespace-nowrap text-[18px] font-black leading-none tracking-wider">{STAMP[r.grade]}</p>
            <p className="mt-1 text-[10px] font-bold" style={TYPE}>
              {p.score}/100
            </p>
          </motion.div>

          <Scale score={p.score} />
        </div>
      </div>

      {/* 단서 · 다음 수사 */}
      <div className="mt-11 grid gap-9 md:grid-cols-2">
        <div>
          <Label text="찾은 단서" />
          <ul className="mt-3 flex flex-col gap-2.5">
            {p.reasons.map((t, i) => (
              <li key={t} className="flex gap-2.5 text-[15px] leading-relaxed">
                <span className="mt-0.5 shrink-0 text-[12px] font-bold opacity-55" style={TYPE}>
                  #{i + 1}
                </span>
                <span>{t}</span>
              </li>
            ))}
          </ul>
        </div>
        <div>
          <Label text="다음에 해 볼 수사" />
          <ul className="mt-3 flex flex-col gap-2.5">
            {p.todo.map((t) => (
              <li key={t} className="flex gap-2.5 text-[15px] leading-relaxed">
                <span className="mt-[3px] size-3.5 shrink-0 rounded-[2px] border-[1.5px]" style={{ borderColor: `${INK}88` }} aria-hidden="true" />
                <span>{t}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>

      {/* 수사 기록 */}
      <button onClick={() => setMore((m) => !m)} className="mt-11 text-[14px] underline underline-offset-4 opacity-70 hover:opacity-100">
        {more ? "점수 계산 기록 접기" : "점수 계산 기록 보기"}
      </button>
      {more && (
        <table className="mt-3 w-full text-[14px]" style={TYPE}>
          <tbody>
            {r.breakdown.map((b) => (
              <tr key={b.factor} className="border-t border-dashed" style={{ borderColor: `${INK}40` }}>
                <td className="py-2 pr-3">{b.factor}</td>
                <td className="py-2 pr-3 text-right">{b.delta > 0 ? `+${b.delta}` : b.delta}</td>
                <td className="py-2 text-[12px] opacity-60">{b.detail}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      {/* 꼬리 */}
      <div className="mt-10 flex flex-col gap-4 border-t-2 border-dashed pt-5 md:flex-row md:items-center md:justify-between" style={{ borderColor: `${INK}40` }}>
        <p className="text-[13px] leading-relaxed opacity-65">{NOTICE}</p>
        <button onClick={onPick} className="shrink-0 rounded-[4px] px-4 py-2.5 text-[14px] font-medium" style={{ background: INK, color: PAPER }}>
          다른 사진 수사 맡기기
        </button>
      </div>
    </motion.div>
  );
}

function Label({ text }: { text: string }) {
  return (
    <p className="inline-block border-b-2 pb-0.5 text-[13px] font-bold tracking-wider" style={{ borderColor: INK }}>
      {text}
    </p>
  );
}

// 점수 눈금 (0 AI ~ 100 실제), 표시는 돋보기
function Scale({ score }: { score: number }) {
  return (
    <div className="mt-9" role="img" aria-label={`100점 만점에 ${score}점, 높을수록 실제 사진에 가까움`}>
      <div className="relative h-9">
        <div className="absolute inset-x-0 top-1/2 h-px" style={{ background: `${INK}66` }} />
        {[0, 30, 55, 80, 100].map((t) => (
          <span key={t} className="absolute top-1/2 h-2.5 w-px -translate-y-1/2" style={{ left: `${t}%`, background: `${INK}66` }} />
        ))}
        <motion.span
          initial={{ left: "0%" }}
          animate={{ left: `${score}%` }}
          transition={{ duration: 1, ease: [0.16, 1, 0.3, 1] }}
          className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2"
        >
          <Search size={26} strokeWidth={2.6} />
        </motion.span>
      </div>
      <div className="flex justify-between text-[12px] opacity-65" style={TYPE}>
        <span>0 · AI로 만든 쪽</span>
        <span>실제 사진 쪽 · 100</span>
      </div>
    </div>
  );
}
