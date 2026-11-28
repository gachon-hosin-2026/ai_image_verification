// 이미지 업로드 영역 (드래그&드롭 + 클릭해서 선택)
// 1. 파일을 고르면 바로 onFile 로 원본 File 을 넘겨 분석 시작 → 미리보기는 Home 이 blob 주소로 만듦 (원본은 손대지 않음)
// 2. 분석 중에는 미리보기 위에 스캔 라인 애니메이션과 "분석 중… N초" 를 표시
// 3. 형식·용량은 화면에서 먼저 한 번 걸러줌 (최종 검사는 백엔드가 다시 함)
// 4. disabled 면 클릭·끌어다 놓기를 받지 않음 (예: 서버 연결 안 됨)
"use client";

import { ImageUp } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useRef, useState } from "react";

const MAX_MB = 20;
const ACCEPT = ["image/jpeg", "image/png", "image/webp"];

// 올릴 수 있는 이미지인지 확인하는 코드
// 1. 형식(JPEG·PNG·WEBP)과 용량(20MB)을 확인 → 문제가 있으면 한국어 오류 문구, 괜찮으면 null
// 2. 업로드 칸·끌어다 놓기·붙여넣기가 모두 이 함수를 씀 → 기준이 한 곳에서 관리됨
export function checkImage(file: File): string | null {
  if (!ACCEPT.includes(file.type)) return "JPEG, PNG, WEBP 이미지만 분석할 수 있습니다.";
  if (file.size > MAX_MB * 1024 * 1024) return `파일 크기가 너무 큽니다. 최대 ${MAX_MB}MB까지 업로드할 수 있습니다.`;
  return null;
}

export function UploadStage({
  previewUrl,
  loading,
  disabled = false,
  onFile,
  onError,
}: {
  previewUrl: string | null;
  loading: boolean;
  disabled?: boolean;
  onFile: (file: File) => void;
  onError: (msg: string) => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const blocked = loading || disabled;

  const pick = (file?: File) => {
    if (!file || blocked) return;
    const problem = checkImage(file);
    if (problem) return onError(problem);
    onFile(file);
  };

  return (
    <div
      role="button"
      tabIndex={blocked ? -1 : 0}
      aria-disabled={blocked}
      aria-label="이미지 파일 선택"
      onDragOver={(e) => {
        e.preventDefault();
        if (!blocked) setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        pick(e.dataTransfer.files[0]);
      }}
      onClick={() => !blocked && inputRef.current?.click()}
      onKeyDown={(e) => {
        if ((e.key === "Enter" || e.key === " ") && !blocked) {
          e.preventDefault();
          inputRef.current?.click();
        }
      }}
      className={`dot-grid group relative flex h-[420px] w-full items-center justify-center overflow-hidden rounded-stage outline-none transition-colors focus-visible:ring-2 focus-visible:ring-white/40 ${
        dragging ? "bg-white/[0.06]" : ""
      } ${blocked ? "cursor-default" : "cursor-pointer"} ${disabled ? "opacity-40" : ""}`}
    >
      <input
        ref={inputRef}
        type="file"
        accept={ACCEPT.join(",")}
        className="hidden"
        onChange={(e) => {
          pick(e.target.files?.[0]);
          e.target.value = "";
        }}
      />

      <AnimatePresence mode="wait">
        {previewUrl ? (
          <motion.div
            key="preview"
            initial={{ opacity: 0, scale: 0.94, filter: "blur(8px)" }}
            animate={{ opacity: 1, scale: 1, filter: "blur(0px)" }}
            exit={{ opacity: 0, scale: 0.96 }}
            className="relative max-h-[360px] max-w-[85%] overflow-hidden rounded-stage"
          >
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={previewUrl} alt="업로드한 이미지" className="max-h-[360px] w-auto object-contain" />
            {loading && (
              <div className="pointer-events-none absolute inset-0 overflow-hidden">
                <div className="absolute inset-0 bg-black/35" />
                <div className="scan-line absolute inset-x-0 h-1/3 bg-gradient-to-b from-transparent via-white/25 to-transparent" />
              </div>
            )}
          </motion.div>
        ) : (
          <motion.div
            key="empty"
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            className="flex flex-col items-center text-center"
          >
            <motion.div
              animate={dragging ? { scale: 1.12, rotate: -6 } : { scale: 1, rotate: 0 }}
              transition={{ type: "spring", stiffness: 300, damping: 18 }}
              className="lift flex size-16 items-center justify-center rounded-[18px] bg-chip-on"
            >
              <ImageUp size={26} strokeWidth={1.6} />
            </motion.div>
            <p className="mt-5 text-[17px] font-medium">{dragging ? "여기에 놓으세요" : "이미지를 끌어다 놓거나 클릭해서 선택"}</p>
            <p className="mt-1.5 text-[13px] text-muted">JPEG · PNG · WEBP, 최대 {MAX_MB}MB · Ctrl+V 로 붙여넣기도 됩니다</p>
          </motion.div>
        )}
      </AnimatePresence>

      {loading && (
        <div className="absolute bottom-4 left-1/2 -translate-x-1/2">
          <Analyzing />
        </div>
      )}
    </div>
  );
}

// "분석 중… 12초" 알약
// 1. 분석 중일 때만 화면에 그려지고, 그려진 순간부터 1초마다 숫자가 올라감 → 다음 분석 때는 새로 그려져 0초부터 다시 셈
// 2. 백엔드 제한 시간이 120초라 오래 걸려도 멈춘 게 아님을 알려줌 (UrlInput 에서도 같이 씀)
export function Analyzing() {
  const [sec, setSec] = useState(0);

  useEffect(() => {
    const timer = setInterval(() => setSec((s) => s + 1), 1000);
    return () => clearInterval(timer);
  }, []);

  return (
    <span className="lift inline-flex h-8 items-center gap-2 rounded-full bg-chip-on px-3.5 text-[13px]" role="status">
      <span className="size-3 animate-spin rounded-full border-2 border-white/25 border-t-white" />
      분석 중… <span className="font-mono text-[12px] text-muted">{sec}초</span>
    </span>
  );
}
