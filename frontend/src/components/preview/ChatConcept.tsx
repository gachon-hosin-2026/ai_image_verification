// 시안 2. 대화형 — 메신저로 물어보듯 사진을 보내면 말풍선으로 답함 (임시)
// 1. 결과가 올 때마다 대화가 아래로 이어짐 (위로 올리면 예전 결과가 남아 있음 → 기록 메뉴가 따로 없음)
// 2. 답 말풍선은 순서대로 조금씩 늦게 나타남 → 사람이 답하는 느낌
"use client";

import { ArrowUp, ImagePlus, Loader2 } from "lucide-react";
import { motion } from "motion/react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import type { AnalysisResult } from "@/lib/types";
import type { ConceptProps } from "./PreviewShell";
import { NOTICE, photoViews, plain } from "./common";

type Extra = "photo" | "detail";
type Thread = { key: number; r: AnalysisResult; extras: Extra[] };

export function ChatConcept({ result, loading, error, onPick, onReset }: ConceptProps) {
  const [threads, setThreads] = useState<Thread[]>([]);
  const [prev, setPrev] = useState<AnalysisResult | null>(null);
  const end = useRef<HTMLDivElement>(null);

  // 새 결과가 오면 대화 한 묶음 추가 (렌더 중 이전 값 비교 방식)
  if (result !== prev) {
    setPrev(result);
    if (result) setThreads((t) => [...t, { key: t.length, r: result, extras: [] }]);
  }

  useEffect(() => {
    end.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [threads, loading]);

  const add = (key: number, x: Extra) =>
    setThreads((t) => t.map((th) => (th.key === key && !th.extras.includes(x) ? { ...th, extras: [...th.extras, x] } : th)));

  return (
    <div className="flex min-h-screen flex-col" style={{ background: "#eef1f5", color: "#16181d", colorScheme: "light" }}>
      <header className="sticky top-0 z-10 flex items-center gap-3 border-b border-black/5 bg-white/90 px-4 py-3 backdrop-blur">
        <button
          onClick={() => {
            setThreads([]);
            onReset();
          }}
          className="flex size-9 items-center justify-center rounded-full bg-[#2f6bff] text-[15px] font-bold text-white"
          aria-label="대화 지우기"
        >
          AI?
        </button>
        <div>
          <p className="text-[15px] font-semibold">사진 확인 도우미</p>
          <p className="text-[12px] text-black/50">사진을 보내면 AI로 만든 건지 봐 드려요</p>
        </div>
      </header>

      <main className="mx-auto flex w-full max-w-xl flex-1 flex-col gap-2.5 px-4 pb-44 pt-5">
        <Bot>안녕하세요. 확인하고 싶은 사진을 보내 주세요. 실제로 찍은 사진인지, AI로 만든 사진인지 봐 드릴게요.</Bot>
        {threads.length === 0 && !loading && (
          <Chips>
            <Chip onClick={onPick}>사진 보내기</Chip>
          </Chips>
        )}

        {threads.map((th) => (
          <ThreadView key={th.key} th={th} onExtra={(x) => add(th.key, x)} onPick={onPick} />
        ))}

        {loading && (
          <>
            <Me>
              <span className="flex items-center gap-2 px-1 py-0.5 text-[15px]">
                <Loader2 size={15} className="animate-spin" /> 사진 보내는 중
              </span>
            </Me>
            <Typing />
          </>
        )}
        {error && <Bot>앗, 확인하지 못했어요. {error}</Bot>}
        <div ref={end} />
      </main>

      {/* 입력 줄 */}
      <div className="fixed inset-x-0 bottom-16 flex justify-center px-4">
        <div className="flex w-full max-w-xl items-center gap-2 rounded-full bg-white p-1.5 shadow-lg ring-1 ring-black/5">
          <button onClick={onPick} className="flex size-10 items-center justify-center rounded-full bg-black/[0.05]" aria-label="사진 보내기">
            <ImagePlus size={19} />
          </button>
          <input disabled placeholder="사진 링크 붙여넣기 (시안에서는 사진만 돼요)" className="min-w-0 flex-1 bg-transparent px-1 text-[15px] outline-none placeholder:text-black/35" />
          <span className="flex size-10 items-center justify-center rounded-full bg-[#2f6bff]/30 text-white">
            <ArrowUp size={19} />
          </span>
        </div>
      </div>
    </div>
  );
}

function ThreadView({ th, onExtra, onPick }: { th: Thread; onExtra: (x: Extra) => void; onPick: () => void }) {
  const p = plain(th.r);
  const views = photoViews(th.r);
  const ghost = views.find((v) => v.id === "ghost") ?? views.find((v) => v.id === "ela")!;
  const Icon = p.icon;
  return (
    <>
      <Me photo>
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={views[0].url} alt="보낸 사진" className="max-h-56 rounded-[14px] object-cover" />
      </Me>

      <Bot delay={0.3}>
        <span className="mb-1.5 inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-[12px] font-semibold" style={{ background: `color-mix(in srgb, ${p.color} 15%, white)`, color: p.color }}>
          <Icon size={13} /> {p.short} · {p.score}점
        </span>
        <p className="text-[17px] font-semibold leading-snug">{p.title}</p>
        <MiniBar score={p.score} color={p.color} />
      </Bot>

      <Bot delay={0.9}>
        <p className="mb-1 font-semibold">이렇게 판단했어요</p>
        <ul className="flex flex-col gap-1">
          {p.reasons.map((t) => (
            <li key={t}>· {t}</li>
          ))}
        </ul>
      </Bot>

      <Bot delay={1.5}>
        <p className="mb-1 font-semibold">이렇게 해 보세요</p>
        <ul className="flex flex-col gap-1">
          {p.todo.map((t) => (
            <li key={t}>· {t}</li>
          ))}
        </ul>
        <p className="mt-2 text-[13px] text-black/45">{NOTICE}</p>
      </Bot>

      {th.extras.map((x) =>
        x === "photo" ? (
          <Bot key={x}>
            <p className="mb-2">{ghost.desc}</p>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={ghost.url} alt={ghost.label} className="max-h-64 rounded-[12px]" />
          </Bot>
        ) : (
          <Bot key={x}>
            <p className="mb-1 font-semibold">점수는 이렇게 나왔어요</p>
            {th.r.breakdown.map((b) => (
              <p key={b.factor} className="flex justify-between gap-4 text-[14px]">
                <span className="text-black/60">{b.factor}</span>
                <span className="font-mono">{b.delta > 0 ? `+${b.delta}` : b.delta}</span>
              </p>
            ))}
            <p className="mt-1 flex justify-between border-t border-black/10 pt-1 text-[14px] font-semibold">
              <span>최종</span>
              <span className="font-mono">{p.score}점</span>
            </p>
          </Bot>
        ),
      )}

      <Chips delay={1.9}>
        {!th.extras.includes("photo") && <Chip onClick={() => onExtra("photo")}>의심 부분 보기</Chip>}
        {!th.extras.includes("detail") && <Chip onClick={() => onExtra("detail")}>점수 계산 보기</Chip>}
        <Chip onClick={onPick}>다른 사진 보내기</Chip>
      </Chips>
    </>
  );
}

function Bot({ children, delay = 0 }: { children: ReactNode; delay?: number }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay, duration: 0.3 }}
      className="max-w-[85%] self-start rounded-[18px] rounded-tl-[6px] bg-white px-4 py-3 text-[15px] leading-relaxed shadow-sm"
    >
      {children}
    </motion.div>
  );
}

function Me({ children, photo = false }: { children: ReactNode; photo?: boolean }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      className={`max-w-[75%] self-end rounded-[18px] rounded-tr-[6px] ${photo ? "bg-transparent" : "bg-[#2f6bff] px-4 py-2.5 text-white"}`}
    >
      {children}
    </motion.div>
  );
}

function Typing() {
  return (
    <div className="flex gap-1 self-start rounded-[18px] rounded-tl-[6px] bg-white px-4 py-4 shadow-sm" aria-label="확인하는 중">
      {[0, 1, 2].map((i) => (
        <motion.span
          key={i}
          className="size-2 rounded-full bg-black/30"
          animate={{ opacity: [0.3, 1, 0.3] }}
          transition={{ repeat: Infinity, duration: 1, delay: i * 0.2 }}
        />
      ))}
    </div>
  );
}

function Chips({ children, delay = 0 }: { children: ReactNode; delay?: number }) {
  return (
    <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay }} className="flex flex-wrap gap-1.5 self-start pl-1">
      {children}
    </motion.div>
  );
}

function Chip({ children, onClick }: { children: ReactNode; onClick: () => void }) {
  return (
    <button onClick={onClick} className="rounded-full border border-[#2f6bff]/40 bg-white px-3.5 py-2 text-[14px] font-medium text-[#2f6bff] hover:bg-[#2f6bff]/5">
      {children}
    </button>
  );
}

function MiniBar({ score, color }: { score: number; color: string }) {
  return (
    <div className="mt-2.5" role="img" aria-label={`100점 만점에 ${score}점`}>
      <div className="h-2 overflow-hidden rounded-full bg-black/[0.07]">
        <motion.div className="h-full rounded-full" style={{ background: color }} initial={{ width: 0 }} animate={{ width: `${Math.max(3, score)}%` }} transition={{ delay: 0.5, duration: 0.8 }} />
      </div>
      <div className="mt-1 flex justify-between text-[11px] text-black/40">
        <span>AI로 만든 쪽</span>
        <span>실제 사진 쪽</span>
      </div>
    </div>
  );
}
