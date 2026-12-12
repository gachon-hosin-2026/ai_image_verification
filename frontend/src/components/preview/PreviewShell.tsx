// 시안 비교용 틀 (임시, 시안을 고르면 preview 폴더째 지움)
// 1. 화면 아래에 떠 있는 조작 막대: 시안 바꾸기(감정서 / 대화형 / 신호등) + 예시 결과(안전·주의·경고·위험) + 내 사진 올리기
// 2. 내 사진은 실제 서버로 분석 (/api/v1/analyze/image, 학습 동의 없음)
// 3. 시안 화면(children)에는 지금 결과·분석 중 여부·사진 고르기 함수를 넘김
"use client";

import Link from "next/link";
import { useState, type ReactNode } from "react";
import { analyzeImage } from "@/lib/api";
import type { AnalysisResult } from "@/lib/types";
import { SAMPLES } from "./samples";

export type ConceptProps = {
  result: AnalysisResult | null;
  loading: boolean;
  error: string | null;
  onPick: () => void; // 사진 고르기 창 열기
  onReset: () => void; // 처음 화면으로
};

const CONCEPTS = [
  { href: "/preview/report", label: "1 감정서" },
  { href: "/preview/chat", label: "2 대화형" },
  { href: "/preview/signal", label: "3 신호등" },
  { href: "/preview/detective", label: "4 탐정" },
];

export function PreviewShell({ current, children }: { current: string; children: (p: ConceptProps) => ReactNode }) {
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [sample, setSample] = useState<string | null>(null);

  const upload = async (file: File) => {
    setLoading(true);
    setError(null);
    setResult(null);
    setSample(null);
    try {
      setResult(await analyzeImage(file, false));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  };

  // 파일 입력칸은 id 로 찾음 (ref 를 쓰면 시안 화면에 함수로 넘길 때 lint 가 렌더 중 접근으로 봄)
  const pick = () => document.getElementById("preview-file")?.click();

  const reset = () => {
    setResult(null);
    setError(null);
    setSample(null);
  };

  return (
    <>
      {children({ result, loading, error, onPick: pick, onReset: reset })}

      <input
        id="preview-file"
        type="file"
        accept="image/*"
        hidden
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) upload(f);
          e.target.value = "";
        }}
      />

      {/* 시안 비교 조작 막대 */}
      <div className="fixed inset-x-0 bottom-3 z-50 flex justify-center px-3">
        <div className="flex max-w-full flex-wrap items-center gap-1 rounded-2xl bg-neutral-900/95 p-1.5 text-[12px] text-white shadow-2xl ring-1 ring-white/10 backdrop-blur">
          {CONCEPTS.map((c) => (
            <Link
              key={c.href}
              href={c.href}
              className={`rounded-xl px-2.5 py-1.5 ${current === c.href ? "bg-white text-black" : "text-white/70 hover:text-white"}`}
            >
              {c.label}
            </Link>
          ))}
          <span className="mx-1 h-4 w-px bg-white/20" />
          {SAMPLES.map((s) => (
            <button
              key={s.id}
              title={s.name}
              onClick={() => {
                setSample(s.id);
                setError(null);
                setResult(s.result);
              }}
              className={`rounded-xl px-2.5 py-1.5 ${sample === s.id ? "bg-white/20" : "text-white/70 hover:text-white"}`}
            >
              {s.label}
            </button>
          ))}
          <button onClick={pick} className="rounded-xl px-2.5 py-1.5 text-white/70 hover:text-white">
            내 사진
          </button>
          <button onClick={reset} className="rounded-xl px-2.5 py-1.5 text-white/70 hover:text-white">
            처음
          </button>
        </div>
      </div>
    </>
  );
}
