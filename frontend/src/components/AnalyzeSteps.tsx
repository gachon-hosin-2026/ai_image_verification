// 분석하기 단계형 카드 (1 넣는 방식 → 2 사진 출처 → 3 업로드·URL 입력)
// 1. 카드 위쪽 진행 칩과 [이전] 버튼으로 지난 단계로 돌아갈 수 있음 → 2·3단계에서 Esc 도 '이전'
// 2. 1·2단계에서 고른 값은 lib/lastPick.ts 에 기억 → 다음 방문 때 미리 선택된 상태로 보임 (단계는 직접 눌러야 넘어감)
// 3. 1단계 카드에 파일을 놓으면 그 파일을 들고 2단계로 감 → 출처를 고르면 바로 분석
// 4. Ctrl+V 로 이미지·http(s) 주소를 붙여넣으면 방식을 자동 선택 → 이번에 출처를 직접 골랐으면 바로 분석, 아니면 2단계로
//    (붙여넣기·Esc 감지는 이 카드가 화면에 있을 때만 켜짐 → 결과·기록·안내 화면에서는 아무 일도 안 함)
// 5. 3단계에서 접근 키가 없으면 미리 안내하고, 서버가 연결 안 됨(offline)일 때만 분석을 막음
// 6. 고른 출처는 화면에서만 씀 → onFile·onUrl 로 Home 에 넘겨 기록·결과 표시에 사용 (백엔드 요청에는 안 보냄)
"use client";

import { ArrowLeft, ImageUp, KeyRound, Link2, Paperclip, WifiOff } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { type DragEvent, useEffect, useEffectEvent, useState, useSyncExternalStore } from "react";
import { accessKey } from "@/lib/accessKey";
import { lastPick, type Method } from "@/lib/lastPick";
import { findSource, SOURCES, type SourceType } from "@/lib/sources";
import { AccessKeyBox } from "./AccessKeyBox";
import { ConsentCheck } from "./ConsentCheck";
import { ActionButton, Card, CardFooter, Chip, NewBadge } from "./ui";
import { checkImage, UploadStage } from "./UploadStage";
import { UrlInput } from "./UrlInput";

type Step = 1 | 2 | 3;
type Pending = { kind: "file"; file: File } | { kind: "url"; url: string };

const STEPS: { n: Step; label: string }[] = [
  { n: 1, label: "1 방식" },
  { n: 2, label: "2 출처" },
  { n: 3, label: "3 분석" },
];

const METHOD_LABEL: Record<Method, string> = { file: "파일", url: "링크" };

export function AnalyzeSteps({
  loading,
  preview,
  offline,
  keyAsked,
  consent,
  onConsent,
  onFile,
  onUrl,
  onError,
}: {
  loading: boolean;
  preview: string | null;
  offline: boolean;
  keyAsked: boolean; // 401 오류 아래에 이미 키 입력칸이 떠 있으면 true → 여기서는 중복으로 안 보여줌
  consent: boolean;
  onConsent: (v: boolean) => void;
  onFile: (file: File, source: SourceType) => void;
  onUrl: (url: string, source: SourceType) => void;
  onError: (msg: string) => void;
}) {
  const pick = useSyncExternalStore(lastPick.subscribe, lastPick.get, lastPick.getServerSnapshot);
  const savedKey = useSyncExternalStore(accessKey.subscribe, accessKey.get, accessKey.getServerSnapshot);
  const [step, setStep] = useState<Step>(1);
  const [pending, setPending] = useState<Pending | null>(null);
  const [pickedNow, setPickedNow] = useState(false);
  const [urlDraft, setUrlDraft] = useState("");
  const [dragging, setDragging] = useState(false);

  const method: Method = pick.method ?? "file";
  const source: SourceType = pick.source ?? "unknown";

  // 들고 있는 파일·URL 로 분석을 시작하는 코드
  // 1. URL 이면 3단계 입력칸에 그 주소를 채워 둠 → 화면에서 무엇을 분석 중인지 보임
  // 2. 서버가 연결 안 됨이면 요청하지 않음 → 3단계에서 이유가 표시됨
  const launch = (p: Pending, s: SourceType) => {
    setPending(null);
    setStep(3);
    if (p.kind === "url") setUrlDraft(p.url);
    if (offline) return;
    if (p.kind === "file") onFile(p.file, s);
    else onUrl(p.url, s);
  };

  // 1단계: 넣는 방식 고르기
  // 1. 고른 값을 기억하고 2단계로 이동
  // 2. 들고 있던 파일·URL 이 고른 방식과 다르면 버림 → 엉뚱한 방식으로 분석되지 않음
  const chooseMethod = (m: Method) => {
    lastPick.setMethod(m);
    if (pending && pending.kind !== m) setPending(null);
    setStep(2);
  };

  // 2단계: 사진 출처 고르기
  // 1. 고른 값을 기억하고 '이번에 직접 골랐음' 으로 표시 → 이후 붙여넣기는 바로 분석
  // 2. 끌어다 놓기·붙여넣기로 들고 온 파일·URL 이 있으면 바로 분석, 없으면 3단계 입력 화면으로
  const chooseSource = (s: SourceType) => {
    lastPick.setSource(s);
    setPickedNow(true);
    if (pending) launch(pending, s);
    else setStep(3);
  };

  // 끌어다 놓기·붙여넣기로 받은 파일·URL 처리
  // 1. 방식을 자동으로 고름(기억도 함)
  // 2. askSource=true(끌어다 놓기)거나 이번에 출처를 직접 고르지 않았으면 들고 2단계로 → 골랐으면 바로 분석
  //    (지난 방문에서 기억된 출처만 있을 때는 바로 분석하지 않음)
  const take = (p: Pending, askSource: boolean) => {
    lastPick.setMethod(p.kind);
    if (!askSource && pickedNow && pick.source) return launch(p, pick.source);
    setPending(p);
    setStep(2);
  };

  // Ctrl+V 붙여넣기 감지
  // 1. 글자 입력칸에서 입력 중이거나 분석 중이면 가로채지 않음
  // 2. 이미지 파일이면 형식·용량을 확인한 뒤 파일 방식, http(s) 주소면 URL 방식
  const onPaste = useEffectEvent((e: ClipboardEvent) => {
    if (loading || isTyping(e.target)) return;
    const file = Array.from(e.clipboardData?.files ?? []).find((f) => f.type.startsWith("image/"));
    if (file) {
      e.preventDefault();
      const problem = checkImage(file);
      if (problem) return onError(problem);
      return take({ kind: "file", file }, false);
    }
    const text = e.clipboardData?.getData("text").trim() ?? "";
    if (/^https?:\/\/\S+$/i.test(text)) {
      e.preventDefault();
      take({ kind: "url", url: text }, false);
    }
  });

  // Esc 감지: 2·3단계에서 한 단계 뒤로 (분석 중에는 무시)
  const onKey = useEffectEvent((e: KeyboardEvent) => {
    if (e.key !== "Escape" || loading || step === 1) return;
    setStep((step - 1) as Step);
  });

  // 이 카드가 화면에 있는 동안만 붙여넣기·Esc 감지를 켬 → 카드가 사라지면(결과·기록·안내 화면) 자동으로 꺼짐
  useEffect(() => {
    const paste = (e: ClipboardEvent) => onPaste(e);
    const key = (e: KeyboardEvent) => onKey(e);
    window.addEventListener("paste", paste);
    window.addEventListener("keydown", key);
    return () => {
      window.removeEventListener("paste", paste);
      window.removeEventListener("keydown", key);
    };
  }, []);

  // 1단계 카드에 파일을 놓았을 때: 확인 후 파일을 들고 2단계로
  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files[0];
    if (!file || loading) return;
    const problem = checkImage(file);
    if (problem) return onError(problem);
    take({ kind: "file", file }, true);
  };

  const footer = {
    1: { title: "이미지 넣기", sub: "파일을 이 카드에 끌어다 놓거나 Ctrl+V 로 붙여넣어도 됩니다" },
    2: { title: "사진 출처", sub: "출처에 따라 점수 읽는 법이 달라집니다 · 분석 요청에는 보내지 않습니다" },
    3:
      method === "file"
        ? { title: "이미지 업로드", sub: "원본 화질 그대로 분석합니다 · 아래에 동의한 경우에만 학습 데이터로 보관합니다" }
        : { title: "URL 분석", sub: "기사·게시글의 대표 이미지를 원본 그대로 분석합니다 · 아래에 동의한 경우에만 학습 데이터로 보관합니다" },
  }[step];

  return (
    <Card wide>
      {/* 진행 표시 + 이전 버튼 */}
      <div className="flex items-center gap-1.5 overflow-x-auto px-1 pb-2 pt-1">
        {step > 1 && (
          <ActionButton onClick={() => setStep((step - 1) as Step)} disabled={loading} className="h-7 flex-none px-3">
            <ArrowLeft size={13} /> 이전
          </ActionButton>
        )}
        {STEPS.map((s) => (
          <Chip
            key={s.n}
            group="steps"
            label={s.label}
            active={step === s.n}
            disabled={loading || s.n > step}
            onClick={() => setStep(s.n)}
          />
        ))}
        {step === 3 && (
          <div className="ml-auto flex gap-1.5">
            <Chip group="pick" label={METHOD_LABEL[method]} active={false} disabled={loading} onClick={() => setStep(1)} />
            <Chip group="pick" label={findSource(source)?.short ?? "출처"} active={false} disabled={loading} onClick={() => setStep(2)} />
          </div>
        )}
      </div>

      <AnimatePresence mode="wait">
        <motion.div
          key={step}
          initial={{ opacity: 0, x: 12 }}
          animate={{ opacity: 1, x: 0 }}
          exit={{ opacity: 0, x: -12 }}
          transition={{ duration: 0.2 }}
        >
          {step === 1 && (
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={onDrop}
              className={`dot-grid flex h-[420px] flex-col items-center justify-center gap-6 rounded-stage px-4 transition-colors ${
                dragging ? "bg-white/[0.06]" : ""
              }`}
            >
              <p className="text-[17px] font-medium">{dragging ? "여기에 놓으세요" : "어떻게 넣을까요?"}</p>
              <div className="flex w-full max-w-[480px] gap-2">
                <ActionButton active={pick.method === "file"} onClick={() => chooseMethod("file")} className="h-28 flex-col gap-2 text-[13px]">
                  <ImageUp size={22} strokeWidth={1.6} />
                  이미지 파일 올리기
                </ActionButton>
                <ActionButton active={pick.method === "url"} onClick={() => chooseMethod("url")} className="h-28 flex-col gap-2 text-[13px]">
                  <Link2 size={22} strokeWidth={1.6} />
                  링크(URL) 붙여넣기
                </ActionButton>
              </div>
            </div>
          )}

          {step === 2 && (
            <div className="dot-grid flex h-[420px] flex-col items-center justify-center gap-5 rounded-stage px-4">
              <p className="text-[17px] font-medium">이 사진은 어디서 왔나요?</p>
              {pending && (
                <p className="flex max-w-full items-center gap-1.5 text-[13px] text-muted">
                  <Paperclip size={13} className="shrink-0" />
                  <span className="truncate">{pending.kind === "file" ? pending.file.name : pending.url}</span>
                  <span className="shrink-0">· 출처를 고르면 바로 분석합니다</span>
                </p>
              )}
              <div className="grid w-full max-w-[560px] grid-cols-1 gap-1.5 sm:grid-cols-2">
                {SOURCES.map((s) => (
                  <ActionButton key={s.id} active={pick.source === s.id} onClick={() => chooseSource(s.id)} className="h-12 px-3 text-[13px]">
                    {s.label}
                  </ActionButton>
                ))}
              </div>
            </div>
          )}

          {step === 3 &&
            (method === "file" ? (
              <UploadStage
                previewUrl={preview}
                loading={loading}
                disabled={offline}
                onFile={(f) => onFile(f, source)}
                onError={onError}
              />
            ) : (
              <UrlInput key={urlDraft} initial={urlDraft} loading={loading} disabled={offline} onSubmit={(u) => onUrl(u, source)} />
            ))}
        </motion.div>
      </AnimatePresence>

      <CardFooter title={footer.title} sub={footer.sub} right={step === 3 ? <NewBadge /> : undefined} />

      {step === 3 && (
        <>
          {offline && (
            <p className="mx-1 mb-1.5 flex items-center gap-2 rounded-card bg-danger/10 px-3 py-2.5 text-[12px] text-danger">
              <WifiOff size={13} className="shrink-0" />
              서버에 연결되지 않아 지금은 분석할 수 없습니다. 연결되면 자동으로 다시 열립니다.
            </p>
          )}
          {!savedKey && !keyAsked && (
            <div className="mx-1 mb-1.5">
              <p className="mb-1.5 flex items-center gap-1.5 px-1 text-[12px] text-muted">
                <KeyRound size={13} className="shrink-0" />
                분석하려면 접근 키가 필요합니다
              </p>
              <div className="max-w-sm">
                <AccessKeyBox />
              </div>
            </div>
          )}
          <ConsentCheck checked={consent} onChange={onConsent} />
        </>
      )}
    </Card>
  );
}

// 지금 글자 입력칸에서 입력 중인지 확인 (그럴 땐 붙여넣기를 가로채지 않음)
// 1. 체크박스·버튼처럼 글자를 넣지 않는 input 은 제외 → 동의 체크박스를 누른 직후에도 붙여넣기가 됨
function isTyping(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable || target.tagName === "TEXTAREA") return true;
  if (target.tagName !== "INPUT") return false;
  return !["checkbox", "radio", "button", "submit", "file"].includes((target as HTMLInputElement).type);
}
