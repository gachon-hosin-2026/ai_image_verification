// 첫 화면 가운데 검사 패널 (탭: 파일 / 사진 주소 / 검사번호로 찾기)
// 1. 파일: 끌어다 놓기·[파일 선택]·Ctrl+V 붙여넣기 → 형식·용량을 먼저 확인(checkImage)하고 onFile
// 2. 사진 주소: 기사·게시글 주소나 이미지 주소 → http(s) 가 없으면 https:// 를 붙여 onUrl
// 3. 검사번호로 찾기: 예전 리포트의 검사번호 → onLookup (서버에 저장된 결과를 다시 불러옴)
// 4. 동의 체크 없이 바로 검사함 → 사진을 넣자마자 막히는 일이 없게. 대신 "외부 서비스로 보내지 않음 · 서버에 저장됨" 안내를 아래에 한 줄로 보여줌
//    → 학습 데이터 동의는 여기서 받지 않음 (결과 화면 피드백 카드에서 따로 받음)
// 5. 입수 경로(어디서 받은 사진인지)는 파일 탭에서만 선택. 사진을 넣으면 바로 검사가 시작되니 사진 넣는 곳 위에 크게 둠
//    → 사진 주소 탭은 묻지 않고 주소로 정함 (SNS 도메인 → SNS, 그 밖 → 웹사이트, lib/sources.ts 의 sourceFromUrl)
//    → 고르면 리포트와 피드백에 같이 표시·저장 (lib/sources.ts), 고른 값은 다음 방문 때도 기억 (lib/lastPick.ts)
// 6. 분석 중에는 미리보기 위에 스캔 라인과 "검사 중… N초"
"use client";

import { ArrowRight, Lock, Upload } from "lucide-react";
import { useEffect, useEffectEvent, useRef, useState, useSyncExternalStore, type ReactNode } from "react";
import { lastPick } from "@/lib/lastPick";
import { SOURCES, sourceFromUrl, type SourceType } from "@/lib/sources";
import { TAB_FOCUS, onTabKeys } from "../ui";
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
  const [url, setUrl] = useState("");
  const [id, setId] = useState("");
  const [dragging, setDragging] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const source: SourceType = pick.source ?? "unknown";

  // 분석 요청 전 확인 (서버 연결 · 분석 중)
  const ready = () => {
    if (loading) return false;
    if (offline) {
      onError("서버에 연결할 수 없어요. 잠시 후 다시 시도해 주세요.");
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
    const full = /^https?:\/\//i.test(v) ? v : `https://${v}`;
    onUrl(full, sourceFromUrl(full));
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
      <div role="tablist" onKeyDown={onTabKeys(TABS.map((t) => t.id), tab, setTab)} className="grid grid-cols-3 border-b border-line">
        {TABS.map((t) => (
          <button
            key={t.id}
            role="tab"
            aria-selected={tab === t.id}
            tabIndex={tab === t.id ? 0 : -1}
            onClick={() => setTab(t.id)}
            className={`relative h-14 text-[15px] outline-none transition-colors focus-visible:bg-brand-soft ${TAB_FOCUS} md:h-[78px] md:text-[17px] ${
              tab === t.id ? "font-semibold text-brand" : "text-text/80 hover:text-text"
            }`}
          >
            {t.label}
            {tab === t.id && <span className="absolute inset-x-0 bottom-0 h-[3px] bg-brand" />}
          </button>
        ))}
      </div>

      <div className="p-5 md:p-10">
        {/* 입수 경로 (파일 탭만) — 사진을 넣으면 바로 검사가 시작되니 먼저 보이게 위에 둠 */}
        {tab === "file" && (
          <div className="mb-6">
            <p className="text-[17px] font-semibold md:text-[18px]">
              어디서 받은 사진인가요? <span className="text-[14px] font-normal text-muted md:text-[15px]">선택 · 고르면 점수 읽는 법을 같이 알려드려요</span>
            </p>
            <div className="mt-3 grid grid-cols-3 gap-2 md:grid-cols-6">
              {SOURCES.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => lastPick.setSource(s.id)}
                  aria-pressed={source === s.id}
                  title={s.label}
                  className={`h-12 rounded-[10px] px-2 text-[15px] outline-none transition-colors focus-visible:ring-2 focus-visible:ring-brand/40 md:text-[16px] ${
                    source === s.id ? "bg-brand-soft font-semibold text-brand ring-2 ring-brand" : "bg-white text-text/80 ring-1 ring-line hover:bg-inset hover:text-text"
                  }`}
                >
                  {s.short}
                </button>
              ))}
            </div>
          </div>
        )}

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
            label="기사·게시글 주소나 사진 주소를 붙여넣으세요."
            note="페이지의 대표 사진 1장을 검사해요. 원하는 사진이 아니면 사진을 직접 저장해서 [파일] 탭으로 올려 주세요. 인스타그램처럼 로그인이 필요한 곳은 잘 안 될 수 있어요."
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

        {/* 사진을 어디에 보내고 저장하는지 안내 (파일·주소 탭) → 검사번호로 다시 열 수 있게 서버에 저장됨 (backend app.db · static/results) */}
        {tab !== "id" && (
          <p className="mt-4 flex items-start justify-center gap-1.5 text-center text-[14px] text-muted">
            <Lock size={14} aria-hidden="true" className="mt-[3px] shrink-0" /> 사진은 외부 서비스로 보내지 않아요. 검사한 사진과 결과는 검사번호로 다시 볼 수 있게 서버에 저장돼요
          </p>
        )}

        {children}
      </div>
    </div>
  );
}

// 한 줄 입력 + 버튼 (사진 주소 · 검사번호 탭)
function Line({
  label,
  note,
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
  note?: string;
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
      {note && <p className="mt-1.5 text-[14px] leading-relaxed text-muted">{note}</p>}
      <div className="mt-4 flex flex-col gap-2 sm:flex-row">
        <input
          autoFocus
          value={value}
          onChange={(e) => onChange(e.target.value)}
          placeholder={placeholder}
          disabled={disabled}
          className={`h-12 min-w-0 flex-1 rounded-[10px] border border-line bg-white px-4 text-[16px] outline-none placeholder:text-muted focus:border-brand ${mono ? "font-mono text-[14px]" : ""}`}
        />
        <button type="submit" disabled={disabled} className="flex h-12 shrink-0 items-center justify-center gap-1.5 rounded-[10px] bg-brand px-6 text-[16px] font-semibold text-white disabled:opacity-60">
          {button} <ArrowRight size={17} />
        </button>
      </div>
      {footer && <div className="mt-4">{footer}</div>}
    </form>
  );
}
