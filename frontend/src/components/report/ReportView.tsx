// 검사 리포트 화면 (분석 결과 · 기록 다시 열기 · 검사번호로 찾기 모두 이 화면)
// 1. 위 카드: 검사한 사진 썸네일(누르면 크게) + 점수 원형 게이지 + 등급 알약 + 의심 신호 개수·조작 범위 + 결론 한 문장 + 파일(링크)·입수 경로·검사번호(옆에 복사)
//    → 그 아래 버튼 한 줄: [결과 이미지 저장] [다른 사진 검사] 검사 기록 보기
// 2. 왼쪽 탭: 탐지 결과(5개 항목 표) / 세부 정보(점수 계산·재압축 확인·수치) / 의심 영역 지도(사진 비교)
//    → 부분 편집 의심이고 지도가 있으면 [의심 영역 지도] 탭으로 처음 열림
//    → 링크로 검사했으면 "링크에서 가져온 사진" 이라고 적음 → 페이지의 대표 사진 1장만 가져오니 엉뚱한 사진(로고 등)을 검사했는지 바로 알 수 있게
// 3. 오른쪽: 결과 요약(점 색 + 한 문장) → 이렇게 해 보세요 → 참고 안내
// 4. 그 아래 피드백 설문 (학습 데이터 동의는 파일로 올린 사진일 때만)
// 5. Mock(시험용 임시 결과)이면 점수·등급을 회색으로, 결론 대신 "AI 판별 모델이 연결되지 않았어요" → 가짜 판정이 진짜처럼 보이지 않음
// 6. 결과 이미지 = 공유용 카드 PNG (lib/shareCard.ts) → 링크는 접근 키가 없는 사람에게 안 열려서 이미지로 공유
//    → 파일로 올린 사진이면 썸네일을 작게 넣음. 검사번호는 키가 있는 사람이 다시 찾을 때 쓰도록 복사만 남김
"use client";

import { Check, Copy, Download, History, LoaderCircle, RotateCcw } from "lucide-react";
import { motion } from "motion/react";
import { useState } from "react";
import { assetUrl } from "@/lib/api";
import { hasClassifier } from "@/lib/breakdown";
import { saveCard } from "@/lib/shareCard";
import { GRADE_INFO } from "@/lib/grade";
import { findSource, type SourceType } from "@/lib/sources";
import { resultStageReady } from "@/lib/stages";
import type { AnalysisResult } from "@/lib/types";
import { useHealth } from "@/lib/useHealth";
import { SCOPE_TEXT, TONE_COLOR, VERDICT, engineRows, summary } from "@/lib/verdict";
import { BreakdownCard } from "../result/BreakdownCard";
import { TAB_FOCUS, onTabKeys } from "../ui";
import { EvidenceCard } from "../result/EvidenceCard";
import { FeedbackCard } from "../result/FeedbackCard";
import { MetricsCard } from "../result/MetricsCard";
import { RecompressCard } from "../result/RecompressCard";

type Tab = "engines" | "details" | "map";
const TABS: { id: Tab; label: string }[] = [
  { id: "engines", label: "탐지 결과" },
  { id: "details", label: "세부 정보" },
  { id: "map", label: "의심 영역 지도" },
];

export function ReportView({
  result,
  mock,
  fileName,
  sourceType,
  upload,
  photo,
  fromUrl,
  onNew,
  onHistory,
}: {
  result: AnalysisResult;
  mock: boolean;
  fileName?: string;
  sourceType?: SourceType;
  upload: boolean; // 파일로 올린 사진인지 (피드백 동의 칸)
  photo?: string; // 방금 올린 사진의 미리보기 주소 (없으면 서버에 저장된 원본을 씀)
  fromUrl?: boolean; // 링크로 검사했는지
  onNew: () => void;
  onHistory: () => void;
}) {
  const { health } = useHealth();
  const dlReady = resultStageReady(health, "dl", mock);
  const rows = engineRows(result, dlReady, sourceType);
  const signals = rows.filter((r) => r.signal).length;
  const g = GRADE_INFO[result.grade];
  const color = mock ? "var(--color-faint)" : g.color;
  const v = VERDICT[result.grade];
  const local = result.manipulation_scope === "LOCAL_EDIT_SUSPECTED" && !mock && Boolean(result.visual_artifacts.ghost_url);
  const [tab, setTab] = useState<Tab>(local ? "map" : "engines");
  const [copied, setCopied] = useState(false);
  const source = findSource(sourceType);

  const [saving, setSaving] = useState<"idle" | "busy" | "done" | "fail">("idle");
  const lines = summary(result, dlReady);
  const original = result.visual_artifacts.original_url;
  const shot = photo ?? (original ? assetUrl(original) : undefined); // 검사한 사진

  const copyId = async () => {
    try {
      await navigator.clipboard.writeText(result.analysis_id);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      window.prompt("이 검사번호를 복사하세요", result.analysis_id);
    }
  };

  const saveImage = async () => {
    setSaving("busy");
    try {
      const r = await saveCard({ result, mock, signals, total: rows.length, lines, photo: shot });
      setSaving(r === "cancelled" ? "idle" : "done");
      if (r !== "cancelled") setTimeout(() => setSaving("idle"), 2500);
    } catch {
      setSaving("fail");
    }
  };

  return (
    <div className="mx-auto max-w-6xl px-4 py-8 md:px-5 md:py-12">
      {/* 위 카드: 결론 */}
      <section className="flex flex-col gap-6 rounded-[20px] border border-line bg-white p-6 md:flex-row md:items-center md:gap-10 md:p-10">
        <div className="flex shrink-0 items-center justify-center gap-6 md:gap-8">
          {shot && (
            <a href={shot} target="_blank" rel="noreferrer" className="group flex w-[120px] flex-col items-center gap-2 outline-none md:w-[150px]" title="크게 보기">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={shot} alt="검사한 사진" className="aspect-square w-full rounded-[12px] border border-line object-cover transition-opacity group-hover:opacity-90 group-focus-visible:ring-4 group-focus-visible:ring-brand/30" />
              <span className={`text-center text-[13px] leading-snug md:text-[14px] ${fromUrl ? "font-semibold text-brand" : "text-muted"}`}>
                {fromUrl ? "링크에서 가져온 사진" : "검사한 사진"}
              </span>
            </a>
          )}
          <Ring score={result.authenticity_score} color={color} />
        </div>
        <div className="min-w-0 flex-1">
          <p className="flex flex-wrap items-center gap-x-3 gap-y-2 text-[15px] text-muted md:text-[17px]">
            <span className="rounded-[8px] px-3 py-1 text-[15px] font-bold md:text-[17px]" style={{ background: `color-mix(in srgb, ${color} 14%, white)`, color }}>
              {mock ? "임시" : g.short}
            </span>
            <span>
              {signals > 0 ? (
                <>
                  {rows.length}개 항목 중 <b className="text-text">{signals}개</b>에서 의심 신호
                </>
              ) : (
                `${rows.length}개 항목에서 뚜렷한 의심 신호 없음`
              )}{" "}
              · 조작 범위: {SCOPE_TEXT[result.manipulation_scope]}
            </span>
          </p>
          <h1 className="mt-3 text-[28px] font-extrabold leading-snug tracking-[-0.02em] md:text-[40px]">
            {mock ? "아직 AI 판별 모델이 연결되지 않았어요" : v.title}
          </h1>
          {mock && <p className="mt-1 text-[15px] text-muted">지금 점수는 화면 확인용 임시 값이에요. 판단에 쓰지 마세요.</p>}
          <dl className="mt-4 flex flex-wrap gap-x-7 gap-y-1.5 text-[15px] md:text-[17px]">
            {fileName && <Meta k={fromUrl ? "링크" : "파일"} v={fileName} />}
            {source && <Meta k="입수 경로" v={source.short} />}
            <Meta k="검사번호" v={result.analysis_id} mono>
              <button
                onClick={copyId}
                aria-label="검사번호 복사"
                className="mt-0.5 flex shrink-0 items-center gap-1 rounded-[6px] px-1.5 py-0.5 text-[13px] text-muted outline-none hover:bg-inset hover:text-text focus-visible:ring-2 focus-visible:ring-brand/30"
              >
                {copied ? <Check size={14} className="text-safe" /> : <Copy size={14} />}
                {copied ? "복사함" : "복사"}
              </button>
            </Meta>
          </dl>
          {/* 버튼 (결론 글 아래 한 줄) */}
          <div className="mt-6 flex flex-col gap-2.5 sm:flex-row sm:flex-wrap sm:items-center">
            <button
              onClick={saveImage}
              disabled={saving === "busy"}
              className="flex h-12 items-center justify-center gap-2 rounded-[12px] bg-brand px-6 text-[16px] font-bold text-white outline-none focus-visible:ring-4 focus-visible:ring-brand/30 disabled:opacity-70 md:h-[52px] md:text-[17px]"
            >
              {saving === "busy" ? <LoaderCircle size={18} className="animate-spin" /> : saving === "done" ? <Check size={18} /> : <Download size={18} />}
              {saving === "busy" ? "만드는 중…" : saving === "done" ? "저장했어요" : "결과 이미지 저장"}
            </button>
            <button onClick={onNew} className="flex h-12 items-center justify-center gap-2 rounded-[12px] border border-line bg-white px-6 text-[16px] outline-none md:h-[52px] md:text-[17px] hover:bg-inset focus-visible:ring-4 focus-visible:ring-brand/20">
              <RotateCcw size={18} /> 다른 사진 검사
            </button>
            <button onClick={onHistory} className="flex h-10 items-center justify-center gap-1.5 rounded-card px-2 text-[15px] text-muted outline-none hover:text-text focus-visible:ring-2 focus-visible:ring-brand/30">
              <History size={16} /> 검사 기록 보기
            </button>
          </div>
          {saving === "fail" && <p className="mt-2 text-[14px] text-danger">이미지를 만들지 못했어요. 화면을 캡처해 주세요.</p>}
        </div>
      </section>

      <div className="mt-7 grid grid-cols-1 gap-7 lg:grid-cols-[minmax(0,1fr)_360px]">
        <div className="flex min-w-0 flex-col gap-7">
          {/* 탭 */}
          <section className="overflow-hidden rounded-[20px] border border-line bg-white">
            <div role="tablist" onKeyDown={onTabKeys(TABS.map((t) => t.id), tab, setTab)} className="flex overflow-x-auto border-b border-line px-2 md:px-4">
              {TABS.map((t) => (
                <button
                  key={t.id}
                  role="tab"
                  aria-selected={tab === t.id}
                  tabIndex={tab === t.id ? 0 : -1}
                  onClick={() => setTab(t.id)}
                  className={`relative h-14 shrink-0 px-4 text-[16px] outline-none transition-colors focus-visible:bg-brand-soft ${TAB_FOCUS} md:h-[72px] md:px-6 md:text-[19px] ${
                    tab === t.id ? "font-semibold text-brand" : "text-text/70 hover:text-text"
                  }`}
                >
                  {t.label}
                  {tab === t.id && <span className="absolute inset-x-0 bottom-0 h-[3px] bg-brand" />}
                </button>
              ))}
            </div>

            {tab === "engines" && <EngineTable rows={rows} />}
            {tab === "details" && (
              <div className="flex flex-col gap-4 bg-inset p-3 md:p-5">
                <BreakdownCard result={result} mock={mock} />
                <RecompressCard result={result} originMock={mock} />
                <MetricsCard result={result} mock={mock} />
              </div>
            )}
            {tab === "map" && (
              <ul className="p-3 md:p-4">
                <EvidenceCard result={result} mock={mock} />
              </ul>
            )}
          </section>

          <FeedbackCard result={result} sourceType={sourceType} upload={upload} />
        </div>

        {/* 오른쪽 */}
        {/* 좁은 화면에서는 결과 요약을 탭보다 먼저 (order-first) → 가장 중요한 요약이 위 카드 바로 아래에 보임 */}
        <aside className="order-first flex flex-col gap-5 lg:order-none">
          <section className="rounded-[20px] border border-line bg-white p-6">
            <h2 className="text-[19px] font-bold">결과 요약</h2>
            <ul className="mt-4 flex flex-col gap-3.5">
              {lines.map((s) => (
                <li key={s.text} className="flex gap-3 text-[16px] leading-relaxed md:text-[17px]">
                  <span className="mt-[0.55em] size-2.5 shrink-0 rounded-full" style={{ background: mock ? TONE_COLOR.none : TONE_COLOR[s.tone] }} aria-hidden="true" />
                  <span>{s.text}</span>
                </li>
              ))}
            </ul>
          </section>
          <section className="rounded-[20px] border border-brand/25 bg-brand-soft p-6">
            <h2 className="text-[19px] font-bold">이렇게 해 보세요</h2>
            <ul className="mt-3 flex flex-col gap-2">
              {v.todo.map((t) => (
                <li key={t} className="text-[16px] leading-relaxed md:text-[17px]">
                  {t}
                </li>
              ))}
            </ul>
          </section>
          <p className="px-1 text-[14px] leading-relaxed text-muted">
            검사 결과는 판단을 돕는 참고 정보이며 진위를 확정하지 않습니다.{" "}
            {hasClassifier(result.breakdown)
              ? "점수는 딥러닝 판별에 촬영 정보·AI 서명 가감과 FFT·ELA 보정을 더한 값이에요."
              : "점수는 딥러닝 판별에 촬영 정보·AI 서명 가감을 더한 값이에요."}
          </p>
        </aside>
      </div>
    </div>
  );
}

function Meta({ k, v, mono, children }: { k: string; v: string; mono?: boolean; children?: React.ReactNode }) {
  return (
    <div className="flex min-w-0 gap-2">
      <dt className="shrink-0 text-muted">{k}</dt>
      <dd className={`min-w-0 break-all font-semibold ${mono ? "font-mono text-[13px] font-normal leading-[1.9] text-muted md:text-[14px]" : ""}`}>{v}</dd>
      {children}
    </div>
  );
}

// 점수 원형 게이지 (위쪽에서 시계 방향으로 점수만큼 채움)
function Ring({ score, color }: { score: number; color: string }) {
  const r = 54;
  const c = 2 * Math.PI * r;
  return (
    <div className="relative size-[150px] shrink-0 md:size-[170px]" role="img" aria-label={`100점 만점에 ${score}점, 높을수록 실제 사진에 가까움`}>
      <svg viewBox="0 0 128 128" className="size-full -rotate-90">
        <circle cx="64" cy="64" r={r} fill="none" stroke="#e5e9f0" strokeWidth="11" />
        <motion.circle
          cx="64"
          cy="64"
          r={r}
          fill="none"
          stroke={color}
          strokeWidth="11"
          strokeLinecap="round"
          strokeDasharray={c}
          initial={{ strokeDashoffset: c }}
          animate={{ strokeDashoffset: c * (1 - Math.max(score, 0.5) / 100) }}
          transition={{ duration: 1, ease: [0.16, 1, 0.3, 1] }}
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className="text-[46px] font-extrabold leading-none tracking-[-0.03em] md:text-[54px]">{score}</span>
        <span className="mt-1 text-[15px] text-muted">/ 100</span>
      </div>
    </div>
  );
}

// 탐지 결과 (검사 엔진 · 결과 · 점수 반영)
// 1. 넓은 화면(md 이상)은 표, 좁은 화면은 항목별 카드 → 휴대폰에서 이름·설명이 중간에 끊기지 않게
function EngineTable({ rows }: { rows: ReturnType<typeof engineRows> }) {
  return (
    <>
    <ul className="divide-y divide-line md:hidden">
      {rows.map((r) => (
        <li key={r.name} className="px-5 py-4">
          <div className="flex items-baseline justify-between gap-3">
            <p className="text-[16px] font-semibold">{r.name}</p>
            <span className={`shrink-0 font-mono text-[16px] ${r.score === "참고" ? "font-sans text-[14px] text-muted" : "font-semibold"}`}>{r.score}</span>
          </div>
          {r.sub && <p className="text-[13px] text-muted">{r.sub}</p>}
          <p className={`mt-2 text-[16px] ${r.tone === "none" ? "text-muted" : "font-semibold"}`} style={r.tone === "none" ? undefined : { color: TONE_COLOR[r.tone] }}>
            {r.result}
          </p>
          {r.detail && <p className="mt-0.5 text-[14px] leading-relaxed text-muted">{r.detail}</p>}
        </li>
      ))}
    </ul>
    <table className="hidden w-full text-left md:table">
      <thead>
        <tr className="border-b border-line bg-inset text-[14px] text-muted md:text-[16px]">
          <th className="px-4 py-4 font-semibold md:px-7">검사 엔진</th>
          <th className="px-2 py-4 font-semibold">결과</th>
          <th className="px-4 py-4 text-right font-semibold md:px-7">점수 반영</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.name} className="border-b border-line last:border-0 align-top">
            <td className="px-4 py-5 md:px-7">
              <p className="text-[16px] font-medium md:text-[18px]">{r.name}</p>
              {r.sub && <p className="mt-0.5 text-[13px] text-muted md:text-[15px]">{r.sub}</p>}
            </td>
            <td className="px-2 py-5">
              <p className={`text-[16px] md:text-[18px] ${r.tone === "none" ? "text-muted" : "font-semibold"}`} style={r.tone === "none" ? undefined : { color: TONE_COLOR[r.tone] }}>
                {r.result}
              </p>
              {r.detail && <p className="mt-0.5 text-[13px] text-muted md:text-[15px]">{r.detail}</p>}
            </td>
            <td className={`px-4 py-5 text-right font-mono text-[16px] md:px-7 md:text-[18px] ${r.score === "참고" ? "font-sans text-muted" : ""}`}>{r.score}</td>
          </tr>
        ))}
      </tbody>
    </table>
    </>
  );
}
