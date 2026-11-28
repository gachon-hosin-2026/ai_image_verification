// URL 입력칸 (분석하기 3단계 카드 안에 들어감, 예전 하단 UrlBar 를 옮긴 것)
// 1. 기사·게시글 주소나 이미지 주소를 넣고 Enter 또는 화살표 버튼 → onSubmit 으로 URL 분석 시작
// 2. http(s) 로 시작하지 않으면 https:// 를 자동으로 붙임
// 3. disabled(서버 연결 안 됨) 이거나 분석 중이면 보낼 수 없음. 분석 중에는 아래에 "분석 중… N초" 표시
// 4. initial 로 붙여넣은 주소를 미리 채워 둘 수 있음
"use client";

import { ArrowUp, Link2 } from "lucide-react";
import { motion } from "motion/react";
import { useState } from "react";
import { Analyzing } from "./UploadStage";

export function UrlInput({
  loading,
  disabled = false,
  initial = "",
  onSubmit,
}: {
  loading: boolean;
  disabled?: boolean;
  initial?: string;
  onSubmit: (url: string) => void;
}) {
  const [value, setValue] = useState(initial);
  const ready = value.trim().length > 3 && !loading && !disabled;

  const submit = () => {
    if (!ready) return;
    const v = value.trim();
    onSubmit(/^https?:\/\//i.test(v) ? v : `https://${v}`);
  };

  return (
    <div className="dot-grid flex h-[420px] w-full flex-col items-center justify-center gap-4 rounded-stage px-4">
      <form
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
        className={`lift flex h-12 w-full max-w-[560px] items-center gap-2 rounded-full border border-line bg-chip-on pl-4 pr-1.5 focus-within:ring-2 focus-within:ring-white/40 ${
          disabled ? "opacity-40" : ""
        }`}
      >
        <Link2 size={16} className="shrink-0 text-muted" />
        <input
          autoFocus
          value={value}
          disabled={disabled || loading}
          onChange={(e) => setValue(e.target.value)}
          placeholder="기사·게시글 URL을 붙여넣으면 대표 이미지를 분석합니다"
          aria-label="분석할 URL"
          className="h-full min-w-0 flex-1 bg-transparent text-[14px] outline-none placeholder:text-faint"
        />
        <motion.button
          type="submit"
          whileTap={{ scale: 0.9 }}
          disabled={!ready}
          className={`flex size-9 shrink-0 items-center justify-center rounded-full outline-none transition-colors focus-visible:ring-2 focus-visible:ring-white/40 ${
            ready ? "bg-white text-black" : "bg-white/10 text-faint"
          }`}
          aria-label="URL 분석"
        >
          {loading ? <span className="size-3.5 animate-spin rounded-full border-2 border-white/25 border-t-white" /> : <ArrowUp size={17} />}
        </motion.button>
      </form>
      {loading ? <Analyzing /> : <p className="text-[13px] text-muted">Enter 를 누르면 분석을 시작합니다</p>}
    </div>
  );
}
