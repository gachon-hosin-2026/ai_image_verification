// 학습 데이터 활용 동의 체크박스 (선택 사항, 결과 화면 피드백 카드에 표시)
// 1. 체크하고 피드백을 보내면 이 사진도 AI 학습 데이터로 보관해도 된다는 뜻 → FeedbackCard 가 sendFeedback 의 trainConsent 로 보냄
// 2. 체크하지 않아도 설문 답은 저장됨. 사진만 보관하지 않음
// 3. 파일로 올린 사진의 결과에만 보임 (링크로 분석한 이미지는 남의 사이트 이미지라 보관하지 않음)
// 4. className 으로 바깥 여백과 배치만 바꿀 수 있음 (기본은 카드 맨 아래용 mx-1 mb-1)
// TODO: 회의에서 동의 문구, 보관 기간이 정해지면 문구 교체
"use client";

import { Check } from "lucide-react";

export function ConsentCheck({
  checked,
  onChange,
  className = "mx-1 mb-1",
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  className?: string;
}) {
  return (
    <label className={`flex cursor-pointer items-start gap-2.5 rounded-card bg-inset px-3 py-2.5 text-[12px] text-muted transition-colors hover:text-text ${className}`}>
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} className="peer sr-only" />
      <span
        aria-hidden
        className={`mt-px flex size-4 shrink-0 items-center justify-center rounded-[5px] border transition-colors peer-focus-visible:ring-2 peer-focus-visible:ring-brand/40 ${
          checked ? "border-brand bg-brand text-white" : "border-faint bg-white"
        }`}
      >
        {checked && <Check size={11} strokeWidth={3} />}
      </span>
      <span>
        <span className="font-medium text-text">(선택) 이 이미지를 AI 학습 데이터로 활용하는 데 동의합니다.</span>
        <br />
        분석 정확도 개선에만 쓰이며, 얼굴 등 개인정보가 담긴 사진은 체크하지 마세요.
      </span>
    </label>
  );
}
