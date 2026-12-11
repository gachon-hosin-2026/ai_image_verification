// 메인 화면 (왼쪽 열: 홈 상자 + 사이드바 / 오른쪽: 가운데 패널)
// 1. view 값으로 가운데 패널 내용을 바꿈: 분석하기 / 분석 기록 / 점수 읽는 법
// 2. 분석 흐름: 단계형 카드(AnalyzeSteps)에서 방식·출처를 고르고 파일·URL 입력 → API 호출 → result 저장 → 결과 카드 표시 + 기록에 추가
// 3. 결과는 요약 카드(SummaryCard: 결론·이유·해 볼 일) + 사진 + 피드백을 먼저 보여주고,
//    점수 게이지·내역서·재압축 확인·세부 수치는 [자세히 보기] 를 눌러야 보임 → 처음 쓰는 사람도 결론부터 읽음
//    → 카드 위에 출처별 해석 도움말 한 줄
// 4. 오류가 나면 [다시 시도] 로 같은 파일·URL·출처로 다시 요청. 401 이면 키 입력칸을 띄우고 저장하면 자동으로 다시 시도
// 5. 홈 상자(좁은 화면은 본문 맨 위 로고)·'새 이미지 분석' 을 누르면 처음 1단계로 돌아감. 요청 번호(runId)로 늦게 온 응답이 화면을 덮어쓰지 않게 함
// 6. 결과가 Mock(임시)인지(resultMock)는 그 결과를 만든 때의 서버 모드로 정함 → 결과 카드(점수·증거·근거·지표·재압축)에 mock 으로 넘김
//    → 새 분석은 응답을 받은 때의 모드로 기록에 저장, 기록을 열면 저장된 모드(없으면 내역서 형식, lib/history.ts 의 recordMock) → 예전 Mock 기록이 실제 모드 화면에서 진짜 판정처럼 보이지 않음
// 7. 결과를 새로 보여줄 때마다(새 분석·기록 열기) shownSeq 를 올려 결과 카드 key 에 붙임
//    → 같은 analysis_id(캐시·같은 기록 다시 열기)여도 카드를 새로 그림 → 시각 증거 기본 탭 등이 그 결과 기준으로 다시 정해짐
//    → key 가 analysis_id 만이면 사라지는 중인 카드가 그대로 다시 쓰여 예전에 고른 탭이 남을 수 있음 (AnimatePresence)
// 8. 학습 데이터 동의는 결과 화면 피드백 카드에서만 받음 → 파일로 올린 결과(method)일 때만 동의 칸을 보여줌
"use client";

import { ChevronDown, Info, RotateCcw, TriangleAlert, X } from "lucide-react";
import { AnimatePresence, MotionConfig, motion } from "motion/react";
import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { AuthError, analyzeImage, analyzeUrl, assetUrl } from "@/lib/api";
import { history, recordMock, type HistoryItem } from "@/lib/history";
import type { Method } from "@/lib/lastPick";
import { findSource, type SourceType } from "@/lib/sources";
import { isDlMode } from "@/lib/breakdown";
import { isMock } from "@/lib/stages";
import type { AnalysisResult } from "@/lib/types";
import { useHealth } from "@/lib/useHealth";
import { AccessKeyBox } from "./AccessKeyBox";
import { AnalyzeSteps } from "./AnalyzeSteps";
import { MobileBar } from "./HomeButton";
import { GuideView } from "./GuideView";
import { HistoryView } from "./HistoryView";
import { BreakdownCard } from "./result/BreakdownCard";
import { EvidenceCard } from "./result/EvidenceCard";
import { FeedbackCard } from "./result/FeedbackCard";
import { MetricsCard } from "./result/MetricsCard";
import { RecompressCard } from "./result/RecompressCard";
import { ScoreCard } from "./result/ScoreCard";
import { SummaryCard } from "./result/SummaryCard";
import { Sidebar, type View } from "./Sidebar";

const HEAD: Record<View, { title: string; desc: string }> = {
  analyze: {
    title: "이 이미지, 진짜일까?",
    desc: "사진을 올리거나 기사 URL을 붙여넣으면 실제 촬영인지 AI 생성인지 0–100점과 근거로 보여드립니다.",
  },
  history: { title: "분석 기록", desc: "이 브라우저에서 분석한 이미지 목록입니다." },
  guide: { title: "점수 읽는 법", desc: "점수와 등급, 각 분석 방법이 무엇을 보는지 설명합니다." },
};

// 분석 요청 한 건 (다시 시도할 때 그대로 다시 씀)
type Job = { kind: "file"; file: File; source: SourceType } | { kind: "url"; url: string; source: SourceType };

// 업로드한 파일의 미리보기 주소 (원본 File 을 그대로 가리키는 blob: 주소, 리사이즈·재인코딩 없음)
type FilePreview = { file: File; url: string };

// 카드가 사라지는 애니메이션(약 0.3~0.5초) 동안 남아 있는 미리보기 이미지가 깨지지 않게 revoke 를 늦추는 시간
const REVOKE_DELAY_MS = 1500;

export function Home() {
  const [view, setViewState] = useState<View>("analyze");
  // 메뉴 바꿀 때 맨 위로 스크롤
  const setView = (v: View) => {
    setViewState(v);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [source, setSource] = useState("");
  const [sourceType, setSourceType] = useState<SourceType | undefined>(undefined);
  const [preview, setPreview] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [needKey, setNeedKey] = useState(false);
  const [retryable, setRetryable] = useState(false); // 요청이 실패한 오류일 때만 [다시 시도] (형식·용량 오류는 제외)
  const [method, setMethod] = useState<Method | undefined>(undefined); // 지금 결과를 파일로 올렸는지 링크로 넣었는지 (피드백 카드 동의 칸용)
  const [details, setDetails] = useState(false); // [자세히 보기] 를 펼쳤는지
  const [stepsKey, setStepsKey] = useState(0);
  const items = useSyncExternalStore(history.subscribe, history.getSnapshot, history.getServerSnapshot);
  const { health, offline } = useHealth();
  const [resultMock, setResultMock] = useState(true); // 지금 보이는 결과가 Mock(임시)인지
  const [shownSeq, setShownSeq] = useState(0); // 결과를 보여준 횟수 (카드 key 용)
  // 응답을 받은 때의 서버 모드를 읽으려고 최신 health 를 ref 에 둠 (start 는 요청을 보낸 때의 값을 들고 있어서)
  const healthRef = useRef(health);
  useEffect(() => {
    healthRef.current = health;
  }, [health]);

  const [blob, setBlob] = useState<FilePreview | null>(null);
  const runId = useRef(0); // 지금 화면이 기다리는 요청 번호
  const lastJob = useRef<Job | null>(null); // [다시 시도] 용

  // 파일 미리보기(blob: 주소)를 정리하는 코드
  // 1. 미리보기가 새 주소로 바뀌었거나(blob 값 변경) Home 이 사라질 때만 예전 주소를 revoke → 쓰는 도중에 해제하지 않음
  // 2. 바뀐 직후에도 사라지는 카드 애니메이션이 잠깐 예전 이미지를 보여주므로 REVOKE_DELAY_MS 뒤에 해제
  //    → 콘솔에 blob:... ERR_FILE_NOT_FOUND 가 뜨지 않고, 메모리도 쌓이지 않음
  useEffect(() => {
    const url = blob?.url;
    if (!url) return;
    return () => {
      setTimeout(() => URL.revokeObjectURL(url), REVOKE_DELAY_MS);
    };
  }, [blob]);

  // 화면에 보여줄 미리보기: 업로드 중이면 blob 주소, 결과·기록이면 서버 이미지 주소
  const shownPreview = blob?.url ?? preview;

  // 분석을 실행하는 코드
  // 1. 요청 번호를 올리고 이번 요청을 lastJob 에 기억 → [다시 시도] 가 같은 파일·URL·출처로 다시 보낼 수 있음
  // 2. 파일은 받은 File 그대로 analyzeImage 에 넘김. 출처(source)는 화면·기록용이라 요청에 넣지 않음
  // 3. 다시 시도처럼 같은 File 이면 미리보기 주소를 그대로 씀 → 이미지가 깜빡이거나 깨지지 않음
  // 4. 응답이 오면 기록에는 항상 저장 → 그 사이 홈으로 갔으면(번호가 달라졌으면) 화면은 건드리지 않음
  const start = async (job: Job) => {
    const id = ++runId.current;
    lastJob.current = job;
    const label = job.kind === "file" ? job.file.name : job.url.replace(/^https?:\/\//, "");
    setLoading(true);
    setError(null);
    setNeedKey(false);
    setResult(null);
    setDetails(false);
    setPreview(null);
    if (job.kind === "file") {
      if (blob?.file !== job.file) setBlob({ file: job.file, url: URL.createObjectURL(job.file) });
    } else setBlob(null);
    try {
      const r = await (job.kind === "file" ? analyzeImage(job.file) : analyzeUrl(job.url));
      // 서버 상태를 아직 못 받았으면(첫 확인 전) 내역서 형식으로 정함 → 실제 모드 결과가 임시로 저장되지 않음
      const mock = healthRef.current ? isMock(healthRef.current) : !isDlMode(r.breakdown);
      history.add(r, label, job.source, mock ? "mock" : "production", job.kind);
      if (id !== runId.current) return;
      setResult(r);
      setResultMock(mock);
      setShownSeq((n) => n + 1);
      setSource(label);
      setSourceType(job.source);
      setMethod(job.kind);
      setBlob(null);
      setPreview(assetUrl(r.visual_artifacts.original_url));
    } catch (e) {
      if (id !== runId.current) return;
      setError((e as Error).message);
      setNeedKey(e instanceof AuthError);
      setRetryable(true);
    } finally {
      if (id === runId.current) setLoading(false);
    }
  };

  // 실패한 요청을 같은 조건으로 다시 보내는 코드
  // 1. lastJob 에 기억해 둔 파일·URL·출처를 그대로 씀 → 사용자가 다시 고를 필요 없음
  const retry = () => {
    if (lastJob.current) start(lastJob.current);
  };

  // 홈 버튼(제목 바)·'새 이미지 분석' 을 눌렀을 때 처음 화면으로 돌아가는 코드
  // 1. 요청 번호(runId)를 올림 → 진행 중이던 분석 결과가 늦게 와도 화면에 안 뜸 (기록에는 저장됨)
  // 2. 결과·오류·접근 키 입력칸·필터·미리보기를 비움 (blob 주소는 위 useEffect 가 카드가 사라진 뒤 정리)
  // 3. stepsKey 를 올려 단계형 카드를 새로 그림 → '분석하기' 1단계에서 새 이미지를 바로 올릴 수 있음
  // 4. 분석하기 화면으로 바꾸고 맨 위로 스크롤
  const goHome = () => {
    runId.current++;
    setBlob(null);
    setResult(null);
    setPreview(null);
    setError(null);
    setNeedKey(false);
    setDetails(false);
    setLoading(false);
    setSourceType(undefined);
    setStepsKey((k) => k + 1);
    setView("analyze");
  };

  // 기록에서 결과를 다시 여는 코드
  // 1. 요청 번호를 올림 → 진행 중이던 분석이 늦게 와도 지금 연 기록을 덮어쓰지 않음
  // 2. 저장된 출처(source_type)도 같이 복원 (예전 기록엔 없을 수 있음)
  const openHistory = (h: HistoryItem) => {
    runId.current++;
    setBlob(null);
    setLoading(false);
    setError(null);
    setNeedKey(false);
    setResult(h.result);
    setResultMock(recordMock(h));
    setShownSeq((n) => n + 1);
    setSource(h.source);
    setSourceType(h.source_type);
    setMethod(h.method);
    setPreview(assetUrl(h.result.visual_artifacts.original_url));
    setDetails(false);
    setView("analyze");
  };

  const cardKey = result ? `${result.analysis_id}-${shownSeq}` : "";
  const hint = result ? findSource(sourceType)?.hint : undefined;

  return (
    <MotionConfig reducedMotion="user">
    <div className="flex min-h-screen gap-4 p-4">
      <Sidebar view={view} onChange={setView} onHome={goHome} historyCount={items.length} />

      <main className="w-full min-w-0 flex-1 rounded-panel bg-panel p-5 md:p-6">
        {/* 좁은 화면용 로고 + 메뉴 칩 (고정하지 않음, 스크롤하면 같이 올라감) */}
        <MobileBar view={view} onView={setView} onHome={goHome} />

        <AnimatePresence mode="wait">
          <motion.div key={view} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -6 }} transition={{ duration: 0.25 }}>
            <h1 className="text-3xl font-semibold tracking-[-0.02em] md:text-4xl">{HEAD[view].title}</h1>
            <p className="mt-3 max-w-2xl text-base leading-relaxed text-muted">{HEAD[view].desc}</p>

            {view === "history" && <HistoryView items={items} onOpen={openHistory} onClear={history.clear} />}
            {view === "guide" && <GuideView />}

            {view === "analyze" && (
              <>
                {/* 새 분석 버튼 */}
                <div className="mt-6 flex min-h-7 items-center gap-1.5 pb-1">
                  {(result || error) && (
                    <button
                      onClick={goHome}
                      className="ml-auto flex h-7 shrink-0 items-center gap-1.5 rounded-full bg-white px-3 text-[13px] font-medium text-black outline-none focus-visible:ring-2 focus-visible:ring-white/40"
                    >
                      <RotateCcw size={13} /> 새 이미지 분석
                    </button>
                  )}
                </div>

                {/* 오류 알림 + 다시 시도 */}
                <AnimatePresence>
                  {error && (
                    <motion.div
                      initial={{ opacity: 0, height: 0 }}
                      animate={{ opacity: 1, height: "auto" }}
                      exit={{ opacity: 0, height: 0 }}
                      className="overflow-hidden"
                    >
                      <div className="mt-4 flex items-center gap-2.5 rounded-stage bg-danger/10 px-4 py-3 text-[13px] text-danger">
                        <TriangleAlert size={15} className="shrink-0" />
                        <span className="flex-1">{error}</span>
                        {retryable && !needKey && (
                          <button
                            onClick={retry}
                            disabled={offline}
                            className="flex h-7 shrink-0 items-center gap-1.5 rounded-full bg-danger/15 px-3 text-[12px] font-medium outline-none transition-colors hover:bg-danger/25 focus-visible:ring-2 focus-visible:ring-white/40 disabled:opacity-40"
                          >
                            <RotateCcw size={12} /> 다시 시도
                          </button>
                        )}
                        <button onClick={() => setError(null)} aria-label="닫기">
                          <X size={14} />
                        </button>
                      </div>
                      {needKey && (
                        <div className="mt-2 max-w-sm">
                          <AccessKeyBox highlight onSaved={retry} />
                          <p className="mt-1.5 px-1 text-[11px] text-faint">키를 저장하면 같은 이미지로 자동으로 다시 분석합니다</p>
                        </div>
                      )}
                    </motion.div>
                  )}
                </AnimatePresence>

                {/* 출처별 해석 도움말 */}
                <AnimatePresence>
                  {hint && (
                    <motion.p
                      key={`hint-${result?.analysis_id}`}
                      initial={{ opacity: 0, y: 6 }}
                      animate={{ opacity: 1, y: 0 }}
                      exit={{ opacity: 0 }}
                      className="mt-4 flex items-start gap-2.5 rounded-stage bg-inset px-4 py-3 text-[13px] text-muted"
                    >
                      <Info size={15} className="mt-px shrink-0" />
                      <span>
                        <span className="font-medium text-text">{findSource(sourceType)?.short}</span> · {hint}
                      </span>
                    </motion.p>
                  )}
                </AnimatePresence>

                <ul className="mt-5 grid grid-cols-1 gap-3 md:grid-cols-2">
                  <AnimatePresence mode="popLayout">
                    {!result && (
                      <AnalyzeSteps
                        key={`steps-${stepsKey}`}
                        loading={loading}
                        preview={shownPreview}
                        offline={offline}
                        keyAsked={needKey}
                        onFile={(file, s) => start({ kind: "file", file, source: s })}
                        onUrl={(url, s) => start({ kind: "url", url, source: s })}
                        onError={(msg) => {
                          setError(msg);
                          setRetryable(false);
                        }}
                      />
                    )}
                    {result && <SummaryCard key={`sum-${cardKey}`} result={result} mock={resultMock} />}
                    {result && <EvidenceCard key={`ev-${cardKey}`} result={result} mock={resultMock} />}
                    {result && <FeedbackCard key={`fb-${cardKey}`} result={result} sourceType={sourceType} upload={method === "file"} />}
                  </AnimatePresence>
                </ul>

                {/* 자세히 보기: 점수 게이지·내역서·재압축 확인·세부 수치 */}
                {result && (
                  <>
                    <button
                      type="button"
                      onClick={() => setDetails((d) => !d)}
                      aria-expanded={details}
                      className="mt-3 flex h-12 w-full items-center justify-center gap-2 rounded-panel bg-box text-[15px] font-medium text-muted outline-none transition-colors hover:text-text focus-visible:ring-2 focus-visible:ring-white/40"
                    >
                      {details ? "자세한 내용 접기" : "자세히 보기 (점수 계산·세부 수치)"}
                      <ChevronDown size={18} aria-hidden="true" className={`transition-transform ${details ? "rotate-180" : ""}`} />
                    </button>
                    <ul className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2">
                      <AnimatePresence mode="popLayout">
                        {details && <ScoreCard key={`score-${cardKey}`} result={result} source={source} sourceType={sourceType} mock={resultMock} />}
                        {details && <BreakdownCard key={`bd-${cardKey}`} result={result} mock={resultMock} />}
                        {details && <RecompressCard key={`rc-${cardKey}`} result={result} originMock={resultMock} />}
                        {details && <MetricsCard key={`mt-${cardKey}`} result={result} mock={resultMock} />}
                      </AnimatePresence>
                    </ul>
                  </>
                )}
              </>
            )}
          </motion.div>
        </AnimatePresence>
      </main>
    </div>
    </MotionConfig>
  );
}
