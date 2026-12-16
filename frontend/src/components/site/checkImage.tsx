// 업로드 전에 화면에서 먼저 하는 확인 + "검사 중… N초" 알약
// 1. 형식(JPEG·PNG·WEBP)과 용량(20MB)을 확인 → 문제가 있으면 한국어 오류 문구, 괜찮으면 null (최종 검사는 백엔드가 다시 함)
// 2. 끌어다 놓기·[파일 선택]·붙여넣기가 모두 이 함수를 씀 → 기준이 한 곳에서 관리됨
"use client";

import { useEffect, useState } from "react";

const MAX_MB = 20;
const ACCEPT = ["image/jpeg", "image/png", "image/webp"];

export function checkImage(file: File): string | null {
  if (!ACCEPT.includes(file.type)) return "JPG, PNG, WEBP 사진만 검사할 수 있어요.";
  if (file.size > MAX_MB * 1024 * 1024) return `파일이 너무 커요. ${MAX_MB}MB까지 올릴 수 있어요.`;
  return null;
}

// "검사 중… 12초" 알약
// 1. 그려진 순간부터 1초마다 숫자가 올라감 → 분석이 오래 걸려도 멈춘 게 아님을 알려줌 (프록시 대기 한도 120초, next.config.ts)
export function Analyzing() {
  const [sec, setSec] = useState(0);
  useEffect(() => {
    const timer = setInterval(() => setSec((s) => s + 1), 1000);
    return () => clearInterval(timer);
  }, []);
  return (
    <span className="inline-flex h-9 items-center gap-2 rounded-full bg-navy px-4 text-[14px] text-white" role="status">
      <span className="size-3.5 animate-spin rounded-full border-2 border-white/25 border-t-white" />
      AI 흔적을 탐지하는 중… <span className="font-mono text-[13px] text-white/60">{sec}초</span>
    </span>
  );
}
