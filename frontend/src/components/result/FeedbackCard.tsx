// 사용자 피드백 카드 (결과 화면 설문 + 학습 데이터 동의)
// 1. 설문: 이미지 종류(필수) → AI 쪽을 고르면 만든 도구(선택) → 분석 결과 평가(필수) → 메모(선택)
//    → 사진 출처는 다시 묻지 않고 첫 화면 검사 패널에서 고른 입수 경로(sourceType)을 같이 보냄
// 2. 파일로 올린 사진의 결과(upload)에만 학습 데이터 동의 칸을 보여줌 → 링크 분석, 방식을 모르는 예전 기록은 설문만
//    → 동의하면 백엔드가 사진, 분석 결과, 설문 답을 학습 데이터 폴더로 복사하고 saved_for_training 으로 알려줌
// 3. [보내기] 를 누르면 /api/v1/feedback 에 저장. 필수 답이 비었으면 안내 문구만 보여주고 보내지 않음
// 4. 한 번 보내면 설문 전체가 저장 결과 메시지로 바뀜. 결과가 바뀌면 Home 이 카드 key 를 바꿔서 처음부터 다시
"use client";

import { CheckCheck } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { type ReactNode, useState } from "react";
import { sendFeedback } from "@/lib/api";
import type { SourceType } from "@/lib/sources";
import type { AnalysisResult, Generator, ResultCheck, UserLabel } from "@/lib/types";
import { ConsentCheck } from "../ConsentCheck";
import { ActionButton, Card, CardFooter, Chip, Stage } from "../ui";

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
    if (!label) return setError("이미지 종류를 골라 주세요");
    if (!check) return setError("분석 결과가 어땠는지 골라 주세요");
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
    <Card>
      <Stage className="px-5 py-5">
        <AnimatePresence mode="wait">
          {sent ? (
            <motion.div key="done" initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }} className="flex flex-col items-center text-center">
              <span className="inline-flex h-10 items-center gap-2 rounded-full bg-inset px-4 text-[14px] font-medium ring-1 ring-line">
                <CheckCheck size={16} className="text-safe" />
                {saved ? "피드백과 사진이 저장되었습니다" : "피드백이 저장되었습니다"}
              </span>
              <p className="mt-3 text-[13px] text-muted">{doneMessage(saved, upload && consent)}</p>
            </motion.div>
          ) : (
            <motion.div key="form" exit={{ opacity: 0 }} className="flex w-full flex-col gap-4">
              <Question title="이 이미지는 어떤 이미지인가요?">
                {LABELS.map((o) => (
                  <Chip key={o.id} group="fb-label" label={o.text} active={label === o.id} onClick={() => chooseLabel(o.id)} />
                ))}
              </Question>
              {label && AI_LIKE.includes(label) && (
                <Question title="어떤 도구로 만들었나요?" hint="선택">
                  {GENERATORS.map((o) => (
                    <Chip key={o.id} group="fb-tool" label={o.text} active={generator === o.id} onClick={() => setGenerator(o.id)} />
                  ))}
                </Question>
              )}
              <Question title="분석 결과는 어땠나요?">
                {CHECKS.map((o) => (
                  <Chip key={o.id} group="fb-check" label={o.text} active={check === o.id} onClick={() => chooseCheck(o.id)} />
                ))}
              </Question>
              <textarea
                value={comment}
                onChange={(e) => setComment(e.target.value)}
                maxLength={2000}
                placeholder="출처나 근거가 있다면 남겨주세요 (선택)"
                className="h-16 w-full resize-none rounded-stage bg-inset p-3 text-[13px] outline-none placeholder:text-faint ring-1 ring-line focus:bg-white focus:ring-brand/40"
              />
              {upload && <ConsentCheck checked={consent} onChange={setConsent} className="" />}
              <div className="grid grid-cols-2 items-center gap-2">
                <div className="min-w-0 pr-1 text-right">
                  <p className="break-keep text-[12px] text-faint">
                    <span className="inline-block">보내기를 누르면 답변은</span>{" "}
                    <span className="inline-block">분석 정확도 개선에 쓰입니다</span>
                  </p>
                  {error && <p className="text-[12px] text-danger">{error}</p>}
                </div>
                <ActionButton onClick={send} disabled={sending} className="w-28 flex-none justify-self-start">
                  {sending ? "보내는 중…" : "보내기"}
                </ActionButton>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </Stage>
      <CardFooter title="판별 결과가 맞았나요?" sub="알려주시면 판별 정확도를 높이는 데 써요" />
    </Card>
  );
}

// 보낸 뒤 안내 문구
// 1. 동의했는데 사진이 저장되지 않았으면(서버에 폴더 설정 없음, 복사 실패) 그 사실을 알려줌
function doneMessage(saved: boolean | null, askedPhoto: boolean): string {
  if (saved) return "사진은 학습 데이터로 보관됩니다. 감사합니다!";
  if (askedPhoto) return "사진은 이번에 학습 데이터로 보관하지 못했습니다. 답변은 저장되었습니다";
  return "분석 정확도 개선에 사용됩니다. 감사합니다!";
}

// 설문 한 문항 (제목 + 선택지 칩)
function Question({ title, hint, children }: { title: string; hint?: string; children: ReactNode }) {
  return (
    <div>
      <p className="mb-2 text-[14px] font-medium">
        {title}
        {hint && <span className="ml-1.5 text-[12px] font-normal text-faint">{hint}</span>}
      </p>
      <div className="flex flex-wrap gap-1.5">{children}</div>
    </div>
  );
}
