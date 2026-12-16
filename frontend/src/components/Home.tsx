// 메인 화면 (남색 머리 줄 + 첫 화면 / 검사 기록 / 리포트)
// 1. 첫 화면: 제목 → 검사 패널(파일 · 사진 주소 · 검사번호로 찾기) → 4개 검사 엔진 → 정확도 → 바닥글
//    → 결과가 오면 리포트 화면(ReportView)으로 바뀜. 검사번호로 찾기는 검사 기록 화면 위쪽과 검사 패널의 탭에 있음
// 2. 분석 흐름: 패널에서 파일·URL 입력 → API 호출 → 결과 저장 → 리포트 표시 + 기록에 추가
// 3. 화면마다 주소가 다름: 첫 화면 / , 검사 기록 /?view=history , 리포트 /?id=검사번호
//    → 화면을 바꿀 때 pushState 로 방문 기록에 쌓음 → 브라우저 뒤로 가기·앞으로 가기가 화면 사이를 오감 (popstate 에서 주소대로 화면을 다시 맞춤)
//    → 처음 열 때나 뒤로 가기로 온 주소에 id 가 있으면: 이 브라우저 기록에 있으면 그대로, 없으면 서버에 저장된 결과를 불러옴 (getAnalysis)
// 4. 오류가 나면 [다시 시도] 로 같은 조건으로 다시 요청. 401 이면 키 입력칸을 띄우고 저장하면 자동으로 다시 시도
// 5. 로고·'다른 사진 검사' 를 누르면 첫 화면으로. 요청 번호(runId)로 늦게 온 응답이 화면을 덮어쓰지 않게 함
// 6. 결과가 Mock(임시)인지(resultMock)는 그 결과를 만든 때의 서버 모드로 정함
//    → 새 분석은 응답을 받은 때의 모드로 기록에 저장, 기록을 열면 저장된 모드(lib/history.ts 의 recordMock)
//    → 검사번호로 불러온 결과는 이 브라우저 기록에 있으면 그 모드, 없으면 지금 서버 모드
// 7. 결과를 새로 보여줄 때마다 shownSeq 를 올려 리포트 key 에 붙임 → 같은 검사번호를 다시 열어도 탭·설문이 처음 상태로
"use client";

import { RotateCcw, TriangleAlert, X } from "lucide-react";
import { MotionConfig } from "motion/react";
import { useEffect, useEffectEvent, useRef, useState, useSyncExternalStore } from "react";
import { AuthError, analyzeImage, analyzeUrl, getAnalysis } from "@/lib/api";
import { isDlMode } from "@/lib/breakdown";
import { history, recordMock, type HistoryItem } from "@/lib/history";
import type { Method } from "@/lib/lastPick";
import type { SourceType } from "@/lib/sources";
import { isMock } from "@/lib/stages";
import type { AnalysisResult } from "@/lib/types";
import { useHealth } from "@/lib/useHealth";
import { AccessKeyBox } from "./AccessKeyBox";
import { HistoryView } from "./HistoryView";
import { ReportView } from "./report/ReportView";
import { Header, type NavTarget } from "./site/Header";
import { Showcase } from "./site/Showcase";
import { Accuracy, Engines, Footer, Hero } from "./site/Landing";
import { UploadPanel } from "./site/UploadPanel";

type View = "home" | "history";

// 요청 한 건 (다시 시도할 때 그대로 다시 씀)
type Job = { kind: "file"; file: File; source: SourceType } | { kind: "url"; url: string; source: SourceType } | { kind: "id"; id: string };

// 업로드한 파일의 미리보기 주소 (원본 File 을 그대로 가리키는 blob: 주소, 리사이즈·재인코딩 없음)
type FilePreview = { file: File; url: string };

export function Home() {
  const [view, setView] = useState<View>("home");
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [fileName, setFileName] = useState<string | undefined>(undefined);
  const [sourceType, setSourceType] = useState<SourceType | undefined>(undefined);
  const [method, setMethod] = useState<Method | undefined>(undefined); // 파일로 올렸는지 링크로 넣었는지 (피드백 동의 칸용)
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [needKey, setNeedKey] = useState(false);
  const [retryable, setRetryable] = useState(false); // 요청이 실패한 오류일 때만 [다시 시도] (형식·용량 오류는 제외)
  const items = useSyncExternalStore(history.subscribe, history.getSnapshot, history.getServerSnapshot);
  const { health, offline } = useHealth();
  const [resultMock, setResultMock] = useState(true);
  const [shownSeq, setShownSeq] = useState(0);
  const healthRef = useRef(health);
  useEffect(() => {
    healthRef.current = health;
  }, [health]);

  const [blob, setBlob] = useState<FilePreview | null>(null);
  const runId = useRef(0);
  const lastJob = useRef<Job | null>(null);

  // 파일 미리보기(blob: 주소)는 바뀌거나 Home 이 사라질 때 정리
  useEffect(() => {
    const url = blob?.url;
    if (!url) return;
    return () => URL.revokeObjectURL(url);
  }, [blob]);

  // 주소창 바꾸기 (리포트 /?id=검사번호 · 검사 기록 /?view=history · 첫 화면 /)
  // 1. 지금 주소와 다를 때만 방문 기록에 새로 쌓음 → 뒤로 가기로 와서 같은 주소면 아무것도 안 쌓임
  // 2. replace: 오류로 첫 화면에 돌아갈 때처럼 기록을 남기지 않을 때
  const setAddress = (to: string, replace = false) => {
    if (window.location.pathname + window.location.search === to) return;
    if (replace) window.history.replaceState(null, "", to);
    else window.history.pushState(null, "", to);
  };

  // 결과를 리포트로 보여주기
  // 1. keepPhoto: 방금 파일로 분석한 결과일 때만 미리보기 사진을 남겨 둠 → 결과 이미지 카드에 작게 넣음 (기록·검사번호로 연 결과엔 사진 없음)
  const show = (r: AnalysisResult, o: { mock: boolean; name?: string; source?: SourceType; method?: Method; keepPhoto?: boolean }) => {
    setResult(r);
    setResultMock(o.mock);
    setFileName(o.name);
    setSourceType(o.source);
    setMethod(o.method);
    setShownSeq((n) => n + 1);
    if (!o.keepPhoto) setBlob(null);
    setAddress(`/?id=${r.analysis_id}`);
    window.scrollTo({ top: 0 });
  };

  // 분석(또는 검사번호 조회)을 실행하는 코드
  // 1. 요청 번호를 올리고 이번 요청을 lastJob 에 기억 → [다시 시도] 가 같은 조건으로 다시 보냄
  // 2. 새 분석 결과는 기록에 항상 저장 → 그 사이 첫 화면으로 갔으면(번호가 달라졌으면) 화면은 건드리지 않음
  // 3. 리포트 화면에서 검사번호 찾기가 실패하면 첫 화면으로 돌아가 오류를 보여줌
  const start = async (job: Job) => {
    const id = ++runId.current;
    lastJob.current = job;
    setLoading(true);
    setError(null);
    setNeedKey(false);
    if (job.kind === "file") {
      if (blob?.file !== job.file) setBlob({ file: job.file, url: URL.createObjectURL(job.file) });
    } else setBlob(null);
    try {
      if (job.kind === "id") {
        const r = await getAnalysis(job.id);
        if (id !== runId.current) return;
        const saved = history.getSnapshot().find((h) => h.result.analysis_id === r.analysis_id);
        show(r, {
          mock: saved ? recordMock(saved) : isMock(healthRef.current),
          name: saved?.source,
          source: saved?.source_type,
          method: saved?.method,
        });
        return;
      }
      const r = await (job.kind === "file" ? analyzeImage(job.file) : analyzeUrl(job.url));
      // 서버 상태를 아직 못 받았으면 내역서 형식으로 정함 → 실제 모드 결과가 임시로 저장되지 않음
      const mock = healthRef.current ? isMock(healthRef.current) : !isDlMode(r.breakdown);
      const label = job.kind === "file" ? job.file.name : job.url.replace(/^https?:\/\//, "");
      history.add(r, label, job.source, mock ? "mock" : "production", job.kind);
      if (id !== runId.current) return;
      show(r, { mock, name: label, source: job.source, method: job.kind, keepPhoto: job.kind === "file" });
    } catch (e) {
      if (id !== runId.current) return;
      setError((e as Error).message);
      setNeedKey(e instanceof AuthError);
      setRetryable(true);
      setResult(null);
      setView("home");
      setAddress("/", true);
      // 오류·키 입력칸은 맨 위 검사 패널에 뜸 → 아래쪽 예시에서 눌렀어도 보이게 올림
      if (job.kind === "id") window.scrollTo({ top: 0 });
    } finally {
      if (id === runId.current) setLoading(false);
    }
  };

  const retry = () => {
    if (lastJob.current) start(lastJob.current);
  };

  // 첫 화면 상태로 되돌리기 (진행 중이던 요청은 무시, 결과·오류·미리보기 비움) — 주소는 건드리지 않음
  const reset = () => {
    runId.current++;
    setBlob(null);
    setResult(null);
    setError(null);
    setNeedKey(false);
    setLoading(false);
    setView("home");
  };

  // 첫 화면으로 (로고 · 다른 사진 검사)
  const goHome = () => {
    reset();
    setAddress("/");
  };

  // 머리 줄 메뉴 (검사하기 / 검사 기록 / 작동 방식 / 정확도)
  const nav = (t: NavTarget) => {
    reset();
    setAddress(t === "history" ? "/?view=history" : "/");
    if (t === "history") {
      setView("history");
      window.scrollTo({ top: 0 });
    } else if (t === "home") {
      window.scrollTo({ top: 0, behavior: "smooth" });
    } else {
      // 첫 화면이 그려진 뒤 그 구역으로 스크롤
      requestAnimationFrame(() => document.getElementById(t)?.scrollIntoView({ behavior: "smooth" }));
    }
  };

  // 기록에서 결과를 다시 열기 (서버에 다시 묻지 않음)
  const openHistory = (h: HistoryItem) => {
    runId.current++;
    setLoading(false);
    setError(null);
    setNeedKey(false);
    show(h.result, { mock: recordMock(h), name: h.source, source: h.source_type, method: h.method });
  };

  const lookup = (id: string) => start({ kind: "id", id });

  // 첫 화면 예시의 [자세히 알아보기] → 이 브라우저 기록에 있으면 그대로, 없으면 검사번호로 불러옴
  const openExample = (id: string) => {
    const saved = items.find((h) => h.result.analysis_id === id);
    if (saved) openHistory(saved);
    else lookup(id);
  };

  // 지금 주소대로 화면 맞추기 (처음 열 때 · 뒤로/앞으로 가기)
  // 1. ?id= → 지금 보고 있는 리포트면 그대로, 이 브라우저 기록에 있으면 서버에 묻지 않고 열고, 없으면 서버에서 불러옴
  // 2. ?view=history → 검사 기록, 그 밖 → 첫 화면
  const syncFromAddress = useEffectEvent(() => {
    const q = new URLSearchParams(window.location.search);
    const id = q.get("id");
    if (id) {
      if (result?.analysis_id === id) return;
      const saved = items.find((h) => h.result.analysis_id === id);
      if (saved) openHistory(saved);
      else start({ kind: "id", id });
      return;
    }
    reset();
    if (q.get("view") === "history") setView("history");
  });

  // 1. 처음 열 때: 화면이 한 번 그려진 뒤(setTimeout) 맞춤 → 개발 모드에서 두 번 실행돼도 정리 함수가 앞의 것을 취소
  // 2. 뒤로/앞으로 가기(popstate): 바뀐 주소대로 다시 맞춤
  useEffect(() => {
    const t = setTimeout(() => {
      if (window.location.search) syncFromAddress();
    }, 0);
    const onPop = () => syncFromAddress();
    window.addEventListener("popstate", onPop);
    return () => {
      clearTimeout(t);
      window.removeEventListener("popstate", onPop);
    };
  }, []);

  return (
    <MotionConfig reducedMotion="user">
      {result ? (
        <>
          <Header cta={false} onNav={nav} />
          <ReportView
            key={`${result.analysis_id}-${shownSeq}`}
            result={result}
            mock={resultMock}
            fileName={fileName}
            sourceType={sourceType}
            upload={method === "file"}
            photo={blob?.url}
            fromUrl={method === "url"}
            onNew={goHome}
          />
        </>
      ) : (
        <>
          <Header active={view === "history" ? "history" : undefined} cta={view === "history"} onNav={nav} />
          {view === "history" ? (
            <main className="mx-auto max-w-6xl px-5 py-12">
              <h1 className="text-[30px] font-bold tracking-[-0.01em]">검사 기록</h1>
              <p className="mt-2 text-[16px] text-muted">이 브라우저에서 검사한 사진 목록이에요. 브라우저 기록을 지우거나 다른 기기에서 열면 보이지 않아요.</p>
              <HistoryView items={items} onOpen={openHistory} onClear={history.clear} onLookup={lookup} />
            </main>
          ) : (
            <main>
              <Hero>
                <UploadPanel
                  loading={loading}
                  preview={blob?.url ?? null}
                  offline={offline}
                  onFile={(file, s) => start({ kind: "file", file, source: s })}
                  onUrl={(url, s) => start({ kind: "url", url, source: s })}
                  onLookup={lookup}
                  onError={(msg) => {
                    setError(msg);
                    setRetryable(false);
                  }}
                >
                  {error && (
                    <div className="mt-5">
                      <div className="flex items-start gap-2.5 rounded-[10px] bg-danger/10 px-4 py-3 text-[15px] text-danger">
                        <TriangleAlert size={18} className="mt-0.5 shrink-0" />
                        <span className="flex-1">{error}</span>
                        {retryable && !needKey && (
                          <button
                            onClick={retry}
                            disabled={offline}
                            className="flex h-8 shrink-0 items-center gap-1.5 rounded-full bg-danger/15 px-3 text-[13px] font-medium hover:bg-danger/25 disabled:opacity-40"
                          >
                            <RotateCcw size={13} /> 다시 시도
                          </button>
                        )}
                        <button onClick={() => setError(null)} aria-label="닫기" className="mt-0.5">
                          <X size={16} />
                        </button>
                      </div>
                      {needKey && (
                        <div className="mt-2 max-w-sm">
                          <AccessKeyBox highlight onSaved={retry} />
                          <p className="mt-1.5 px-1 text-[12px] text-muted">키를 저장하면 같은 사진으로 자동으로 다시 검사해요</p>
                        </div>
                      )}
                    </div>
                  )}
                </UploadPanel>
              </Hero>
              <Showcase onDetail={openExample} />
              <Engines />
              <Accuracy />
            </main>
          )}
          <Footer />
        </>
      )}
    </MotionConfig>
  );
}
