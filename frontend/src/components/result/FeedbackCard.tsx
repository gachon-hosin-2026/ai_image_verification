// 사용자 피드백 카드 (리포트 아래 설문 + 학습 데이터 동의)
// 1. 맨 위 제목이 곧 첫 질문 "판별 결과가 맞았나요?" → 바로 아래 맞았어요 / 틀렸어요 / 애매해요 (필수)
//    → 같은 뜻의 질문을 두 번 묻지 않음. 누를 수 없는 제목 줄(예전 CardFooter)도 없앰
// 2. 이어서 실제로는 어떤 이미지인지(필수) → AI 쪽을 고르면 만든 도구(선택) → 메모(선택)
//    → 사진 출처는 다시 묻지 않고 첫 화면 검사 패널에서 고른 입수 경로(sourceType)을 같이 보냄
// 3. 파일로 올린 사진의 결과(upload)에만 학습 데이터 동의 칸을 보여줌 → 링크 분석, 방식을 모르는 예전 기록은 설문만
//    → 동의하면 백엔드가 사진, 분석 결과, 설문 답을 학습 데이터 폴더로 복사하고 saved_for_training 으로 알려줌
// 4. [보내기] 를 누르면 /api/v1/feedback 에 저장. 필수 답이 비었으면 안내 문구만 보여주고 보내지 않음
// 5. 한 번 보내면 설문 전체가 저장 결과 메시지로 바뀜. 결과가 바뀌면 Home 이 카드 key 를 바꿔서 처음부터 다시
"use client";

import { CheckCheck } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { type ReactNode, useState } from "react";
import { sendFeedback } from "@/lib/api";
import type { SourceType } from "@/lib/sources";
import type { AnalysisResult, Generator, ResultCheck, UserLabel } from "@/lib/types";
import { ConsentCheck } from "../ConsentCheck";

const LABELS: { id: UserLabel; text: string }[] = [
  { id: "REAL", text: "실제 사진" },
  { id: "AI", text: "AI로 만든 이미지" },
  { id: "EDITED", text: "AI로 일부만 고친 사진" },
  { id: "UNKNOWN", text: "잘 모르겠어요" },
];

const GENERATORS: { id: Generator; text: string }[] = [
  { id: "CHATGPT", text: "ChatGPT" },
  { id: "GEMINI", text: "Gemini" },
  { id: "OTHER", text: "기타" },
  { id: "UNKNOWN", text: "모름" },
];

const CHECKS: { id: ResultCheck; text: string }[] = [
  { id: "RIGHT", text: "맞았어요" },
  { id: "WRONG", text: "틀렸어요" },
  { id: "UNSURE", text: "애매해요" },
];

// 도구 질문을 보여주는 이미지 종류 (AI 로 만들었거나 일부를 고친 사진)
const AI_LIKE: UserLabel[] = ["AI", "EDITED"];

export function FeedbackCard({
  result,
  sourceType,
  upload,
}: {
  result: AnalysisResult;
  sourceType?: SourceType;
  upload: boolean; // 파일로 올린 사진의 결과인지 (동의 칸 표시)
}) {
  const [label, setLabel] = useState<UserLabel | null>(null);
  const [generator, setGenerator] = useState<Generator | null>(null);
  const [check, setCheck] = useState<ResultCheck | null>(null);
  const [comment, setComment] = useState("");
  const [consent, setConsent] = useState(false);
  const [sending, setSending] = useState(false);
  const [saved, setSaved] = useState<boolean | null>(null); // 보낸 뒤: 사진까지 학습 데이터로 저장됐는지 (보내기 전 null)
  const [error, setError] = useState<string | null>(null);

  const sent = saved !== null;

  // 이미지 종류 고르기
  // 1. AI 쪽이 아니면 골라 둔 도구를 지움 → 도구 질문이 사라져도 예전 값이 같이 가지 않음
  const chooseLabel = (l: UserLabel) => {
    setLabel(l);
    if (!AI_LIKE.includes(l)) setGenerator(null);
    setError(null);
  };

  // 결과 평가 고르기
  const chooseCheck = (c: ResultCheck) => {
    setCheck(c);
    setError(null);
  };

  // 설문 보내기
  // 1. 필수 답(이미지 종류, 결과 평가)이 비었으면 안내 문구만
  // 2. 동의는 파일로 올린 사진일 때만 보냄
  const send = async () => {
    if (!check) return setError("판별 결과가 맞았는지 골라 주세요");
    if (!label) return setError("실제로는 어떤 이미지인지 골라 주세요");
    setError(null);
    setSending(true);
    try {
      const r = await sendFeedback(result.analysis_id, {
        label,
        generator: generator ?? undefined,
        route: sourceType,
        resultCheck: check,
        comment: comment || undefined,
        trainConsent: upload && consent,
      });
      setSaved(r.saved_for_training);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSending(false);
    }
  };

  return (
    <section className="rounded-[20px] border border-line bg-white p-6 md:p-8">
      <AnimatePresence mode="wait">
        {sent ? (
          <motion.div key="done" initial={{ opacity: 0, scale: 0.96 }} animate={{ opacity: 1, scale: 1 }} className="flex flex-col items-center py-4 text-center">
            <CheckCheck size={32} className="text-safe" aria-hidden="true" />
            <p className="mt-3 text-[18px] font-bold">{saved ? "피드백과 사진이 저장되었어요" : "피드백이 저장되었어요"}</p>
            <p className="mt-1.5 text-[15px] text-muted">{doneMessage(saved, upload && consent)}</p>
          </motion.div>
        ) : (
          <motion.div key="form" exit={{ opacity: 0 }} className="flex flex-col gap-6">
            <div>
              <h2 className="text-[19px] font-bold md:text-[21px]">판별 결과가 맞았나요?</h2>
              <p className="mt-1 text-[14px] text-muted md:text-[15px]">알려 주시면 판별 정확도를 높이는 데 써요</p>
              <div className="mt-4">
                <Options items={CHECKS} value={check} onPick={chooseCheck} cols="grid-cols-3" />
              </div>
            </div>
            <Question title="실제로는 어떤 이미지인가요?">
              <Options items={LABELS} value={label} onPick={chooseLabel} cols="grid-cols-2 md:grid-cols-4" />
            </Question>
            {label && AI_LIKE.includes(label) && (
              <Question title="어떤 도구로 만들었나요?" hint="선택">
                <Options items={GENERATORS} value={generator} onPick={setGenerator} cols="grid-cols-2 md:grid-cols-4" />
              </Question>
            )}
            <Question title="출처나 근거" hint="선택">
              <textarea
                value={comment}
                onChange={(e) => setComment(e.target.value)}
                maxLength={2000}
                aria-label="출처나 근거 (선택)"
                placeholder="예: 원본 기사 주소, 직접 찍은 사진 등"
                className="h-20 w-full resize-none rounded-[10px] bg-inset p-3 text-[15px] outline-none ring-1 ring-line placeholder:text-faint focus:bg-white focus:ring-2 focus:ring-brand/40"
              />
            </Question>
            {upload && <ConsentCheck checked={consent} onChange={setConsent} className="" />}
            <div className="flex flex-col items-stretch gap-2 sm:flex-row sm:items-center sm:justify-between">
              <p className="text-[13px] text-muted">
                {error ? <span className="font-medium text-danger">{error}</span> : "보내기를 누르면 답변은 분석 정확도 개선에 쓰여요"}
              </p>
              <button
                onClick={send}
                disabled={sending}
                className="h-12 shrink-0 rounded-[12px] bg-brand px-8 text-[16px] font-bold text-white outline-none focus-visible:ring-4 focus-visible:ring-brand/30 disabled:opacity-60"
              >
                {sending ? "보내는 중…" : "보내기"}
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </section>
  );
}

// 보낸 뒤 안내 문구
// 1. 동의했는데 사진이 저장되지 않았으면(서버에 폴더 설정 없음, 복사 실패) 그 사실을 알려줌
function doneMessage(saved: boolean | null, askedPhoto: boolean): string {
  if (saved) return "사진은 학습 데이터로 보관됩니다. 감사합니다!";
  if (askedPhoto) return "사진은 이번에 학습 데이터로 보관하지 못했습니다. 답변은 저장되었습니다";
  return "분석 정확도 개선에 사용됩니다. 감사합니다!";
}

// 설문 한 문항 (제목 + 내용)
function Question({ title, hint, children }: { title: string; hint?: string; children: ReactNode }) {
  return (
    <div>
      <p className="text-[16px] font-semibold md:text-[17px]">
        {title}
        {hint && <span className="ml-1.5 text-[13px] font-normal text-muted">{hint}</span>}
      </p>
      <div className="mt-3">{children}</div>
    </div>
  );
}

// 선택지 버튼 묶음 (하나만 고름, 첫 화면 입수 경로 버튼과 같은 모양)
function Options<T extends string>({ items, value, onPick, cols }: { items: { id: T; text: string }[]; value: T | null; onPick: (v: T) => void; cols: string }) {
  return (
    <div role="radiogroup" className={`grid gap-2 ${cols}`}>
      {items.map((o) => (
        <button
          key={o.id}
          type="button"
          role="radio"
          aria-checked={value === o.id}
          onClick={() => onPick(o.id)}
          className={`min-h-12 rounded-[10px] px-2 py-2 text-[15px] outline-none transition-colors focus-visible:ring-2 focus-visible:ring-brand/40 md:text-[16px] ${
            value === o.id ? "bg-brand-soft font-semibold text-brand ring-2 ring-brand" : "bg-white text-text/80 ring-1 ring-line hover:bg-inset hover:text-text"
          }`}
        >
          {o.text}
        </button>
      ))}
    </div>
  );
}
