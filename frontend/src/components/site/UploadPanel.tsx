// 첫 화면 가운데 검사 패널 (탭: 파일 / 사진 주소 / 검사번호로 찾기)
// 1. 파일: 끌어다 놓기·[파일 선택]·Ctrl+V 붙여넣기 → 형식·용량을 먼저 확인(checkImage)하고 onFile
// 2. 사진 주소: 기사·게시글 주소나 이미지 주소 → http(s) 가 없으면 https:// 를 붙여 onUrl
// 3. 검사번호로 찾기: 예전 리포트의 검사번호 → onLookup (서버에 저장된 결과를 다시 불러옴)
// 4. 분석 요청 전에 "외부로 보내지 않고 AIPI 서버에서만 분석" 동의 체크가 필요함 → 안 했으면 안내만 하고 보내지 않음
//    → 학습 데이터 동의는 여기서 받지 않음 (결과 화면 피드백 카드에서 따로 받음)
// 5. 입수 경로(어디서 받은 사진인지)는 선택. 고르면 리포트와 피드백에 같이 표시·저장 (lib/sources.ts), 고른 값은 다음 방문 때도 기억 (lib/lastPick.ts)
// 6. 분석 중에는 미리보기 위에 스캔 라인과 "검사 중… N초"
"use client";

import { ArrowRight, Check, Upload } from "lucide-react";
import { useEffect, useEffectEvent, useRef, useState, useSyncExternalStore, type ReactNode } from "react";
import { lastPick } from "@/lib/lastPick";
import { SOURCES, type SourceType } from "@/lib/sources";
import { Analyzing, checkImage } from "./checkImage";

type Tab = "file" | "url" | "id";
const TABS: { id: Tab; label: string }[] = [
  { id: "file", label: "파일" },
  { id: "url", label: "사진 주소" },
  { id: "id", label: "검사번호로 찾기" },
];

export function UploadPanel({
  loading,
  preview,
  offline,
  onFile,
  onUrl,
  onLookup,
  onError,
  children,
}: {
  loading: boolean;
  preview: string | null;
  offline: boolean;
  onFile: (file: File, source: SourceType) => void;
  onUrl: (url: string, source: SourceType) => void;
  onLookup: (id: string) => void;
  onError: (msg: string) => void;
  children?: ReactNode; // 오류 알림 등 패널 안 아래쪽에 붙일 것
}) {
  const pick = useSyncExternalStore(lastPick.subscribe, lastPick.get, lastPick.getServerSnapshot);
  const [tab, setTab] = useState<Tab>("file");
  const [agree, setAgree] = useState(false);
  const [nudge, setNudge] = useState(false); // 동의 없이 보내려 했을 때 체크칸 강조
  const [url, setUrl] = useState("");
  const [id, setId] = useState("");
  const [dragging, setDragging] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const source: SourceType = pick.source ?? "unknown";

  // 분석 요청 전 확인 (동의 · 서버 연결 · 분석 중)
  const ready = () => {
    if (loading) return false;
    if (offline) {
      onError("서버에 연결할 수 없어요. 잠시 후 다시 시도해 주세요.");
      return false;
    }
    if (!agree) {
      setNudge(true);
      return false;
    }
    return true;
  };

  const sendFile = (file?: File) => {
    if (!file || !ready()) return;
    const problem = checkImage(file);
    if (problem) return onError(problem);
    onFile(file, source);
  };

  const sendUrl = () => {
    const v = url.trim();
    if (v.length < 4 || !ready()) return;
    onUrl(/^https?:\/\//i.test(v) ? v : `https://${v}`, source);
  };

  // Ctrl+V 붙여넣기: 이미지면 파일 검사, http 주소면 사진 주소 탭에 채움
  const onPaste = useEffectEvent((e: ClipboardEvent) => {
    const t = e.target as HTMLElement | null;
    if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA")) return;
    const file = Array.from(e.clipboardData?.files ?? []).find((f) => f.type.startsWith("image/"));
    if (file) {
      e.preventDefault();
      setTab("file");
      sendFile(file);
      return;
    }
    const text = e.clipboardData?.getData("text")?.trim();
    if (text && /^https?:\/\//i.test(text)) {
      setTab("url");
      setUrl(text);
    }
  });
  useEffect(() => {
    const h = (e: ClipboardEvent) => onPaste(e);
    window.addEventListener("paste", h);
    return () => window.removeEventListener("paste", h);
  }, []);

  return (
    <div className="overflow-hidden rounded-[18px] border border-line bg-white shadow-[0_10px_40px_rgba(15,23,42,0.10)]">
      {/* 탭 */}
      <div role="tablist" className="grid grid-cols-3 border-b border-line">
        {TABS.map((t) => (
          <button
            key={t.id}
            role="tab"
            aria-selected={tab === t.id}
            onClick={() => setTab(t.id)}
            className={`relative h-14 text-[15px] outline-none transition-colors focus-visible:bg-brand-soft md:h-[78px] md:text-[17px] ${
              tab === t.id ? "font-semibold text-brand" : "text-text/80 hover:text-text"
            }`}
          >
            {t.label}
            {tab === t.id && <span className="absolute inset-x-0 bottom-0 h-[3px] bg-brand" />}
          </button>
        ))}
      </div>

      <div className="p-5 md:p-10">
        {tab === "file" && (
          <div
            role="button"
            tabIndex={0}
            aria-label="검사할 사진 파일 선택"
            onClick={() => !loading && input.current?.click()}
            onKeyDown={(e) => {
              if ((e.key === "Enter" || e.key === " ") && !loading) {
                e.preventDefault();
                input.current?.click();
              }
            }}
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              sendFile(e.dataTransfer.files[0]);
            }}
            className={`relative flex min-h-[260px] cursor-pointer flex-col items-center justify-center overflow-hidden rounded-[14px] border-2 border-dashed px-4 py-8 text-center outline-none transition-colors focus-visible:border-brand md:min-h-[340px] ${
              dragging ? "border-brand bg-brand-soft" : "border-line bg-inset"
            }`}
          >
            <input
              ref={input}
              type="file"
              accept="image/jpeg,image/png,image/webp"
              className="hidden"
              onChange={(e) => {
                sendFile(e.target.files?.[0]);
                e.target.value = "";
              }}
            />
            {preview ? (
              <div className="relative overflow-hidden rounded-card">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={preview} alt="검사 중인 사진" className="max-h-[260px] w-auto object-contain" />
                {loading && (
                  <div className="pointer-events-none absolute inset-0 overflow-hidden">
                    <div className="absolute inset-0 bg-navy/30" />
                    <div className="scan-line absolute inset-x-0 h-1/3 bg-gradient-to-b from-transparent via-sky/40 to-transparent" />
                  </div>
                )}
              </div>
            ) : (
              <>
                <Upload size={44} strokeWidth={1.8} className="text-brand" aria-hidden="true" />
                <p className="mt-5 text-[18px] font-medium md:text-[20px]">{dragging ? "여기에 놓으세요" : "검사할 사진을 끌어다 놓으세요"}</p>
                <span className="mt-5 inline-flex h-12 items-center rounded-[10px] bg-brand px-7 text-[16px] font-semibold text-white">파일 선택</span>
                <p className="mt-5 text-[14px] text-muted">JPG · PNG · WEBP · 최대 20MB · Ctrl+V 로 붙여넣기도 돼요</p>
              </>
            )}
            {loading && (
              <div className="mt-5">
                <Analyzing />
              </div>
            )}
          </div>
        )}

        {tab === "url" && (
          <Line
            label="기사·게시글 주소나 사진 주소를 붙여넣으세요. 대표 사진을 찾아 검사해요."
            value={url}
            onChange={setUrl}
            placeholder="https://"
            button={loading ? "검사 중…" : "검사하기"}
            disabled={loading}
            onSubmit={sendUrl}
            footer={loading ? <Analyzing /> : undefined}
          />
        )}

        {tab === "id" && (
          <Line
            label="리포트에 적힌 검사번호로 예전 결과를 다시 볼 수 있어요."
            value={id}
            onChange={setId}
            placeholder="예: 4640f9df-0beb-4e6b-81dc-4b4e4e6d80c6"
            mono
            button="찾기"
            disabled={loading}
            onSubmit={() => id.trim() && onLookup(id.trim())}
          />
        )}

        {/* 입수 경로 (파일·주소 탭) */}
        {tab !== "id" && (
          <div className="mt-6">
            <p className="text-[14px] font-medium">
              어디서 받은 사진인가요? <span className="font-normal text-faint">선택</span>
            </p>
            <div className="mt-2 flex flex-wrap gap-1.5">
              {SOURCES.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => lastPick.setSource(s.id)}
                  aria-pressed={source === s.id}
                  className={`h-9 rounded-full px-3.5 text-[14px] outline-none transition-colors focus-visible:ring-2 focus-visible:ring-brand/40 ${
                    source === s.id ? "bg-brand-soft font-medium text-brand ring-1 ring-brand/40" : "bg-inset text-muted ring-1 ring-line hover:text-text"
                  }`}
                >
                  {s.short}
                </button>
              ))}
            </div>
          </div>
        )}

        {/* 동의 */}
        {tab !== "id" && (
          <label className={`mt-6 flex cursor-pointer items-start gap-3 rounded-card p-1 text-[15px] ${nudge && !agree ? "bg-danger/5 ring-1 ring-danger/40" : ""}`}>
            <input
              type="checkbox"
              checked={agree}
              onChange={(e) => {
                setAgree(e.target.checked);
                setNudge(false);
              }}
              className="peer sr-only"
            />
            <span
              aria-hidden="true"
              className={`mt-0.5 flex size-5 shrink-0 items-center justify-center rounded-[5px] border-2 transition-colors peer-focus-visible:ring-2 peer-focus-visible:ring-brand/40 ${
                agree ? "border-brand bg-brand text-white" : "border-faint bg-white"
              }`}
            >
              {agree && <Check size={13} strokeWidth={3.5} />}
            </span>
            <span className="text-text/80">
              사진은 외부로 보내지 않고 AIPI 서버에서만 분석하는 데 동의합니다
              {nudge && !agree && <span className="mt-0.5 block text-[13px] text-danger">검사하려면 먼저 동의에 체크해 주세요</span>}
            </span>
          </label>
        )}

        {children}
      </div>
    </div>
  );
}

// 한 줄 입력 + 버튼 (사진 주소 · 검사번호 탭)
function Line({
  label,
  value,
  onChange,
  placeholder,
  button,
  disabled,
  mono,
  onSubmit,
  footer,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
  placeholder: string;
  button: string;
  disabled?: boolean;
  mono?: boolean;
  onSubmit: () => void;
  footer?: ReactNode;
}) {
  return (
    <form
      className="flex min-h-[200px] flex-col justify-center rounded-[14px] bg-inset p-5 md:min-h-[260px] md:p-8"
      onSubmit={(e) => {
        e.preventDefault();
        onSubmit();
      }}
    >
      <p className="text-[16px] font-medium">{label}</p>
      <div className="mt-4 flex flex-col gap-2 sm:flex-row">
        <input
          autoFocus
          value={value}
          onChange={(e) => onChange(e.target.value)}
          placeholder={placeholder}
          disabled={disabled}
          className={`h-12 min-w-0 flex-1 rounded-[10px] border border-line bg-white px-4 text-[16px] outline-none placeholder:text-faint focus:border-brand ${mono ? "font-mono text-[14px]" : ""}`}
        />
        <button type="submit" disabled={disabled} className="flex h-12 shrink-0 items-center justify-center gap-1.5 rounded-[10px] bg-brand px-6 text-[16px] font-semibold text-white disabled:opacity-60">
          {button} <ArrowRight size={17} />
        </button>
      </div>
      {footer && <div className="mt-4">{footer}</div>}
    </form>
  );
}
