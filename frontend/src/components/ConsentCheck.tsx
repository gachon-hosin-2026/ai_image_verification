// 학습 데이터 활용 동의 체크박스 (선택 사항, 분석하기 3단계에 표시)
// 1. 체크하면 이번 업로드·URL 분석 이미지를 AI 학습 데이터로 보관해도 된다는 뜻 → Home 이 분석 요청에 train_consent 로 같이 보냄
// 2. 체크하지 않아도 분석은 똑같이 됨
// TODO: 회의에서 동의 문구·보관 기간이 정해지면 문구 교체
"use client";

import { Check } from "lucide-react";

export function ConsentCheck({ checked, onChange }: { checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="mx-1 mb-1 flex cursor-pointer items-start gap-2.5 rounded-card bg-inset px-3 py-2.5 text-[12px] text-muted transition-colors hover:text-text">
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} className="peer sr-only" />
      <span
        aria-hidden
        className={`mt-px flex size-4 shrink-0 items-center justify-center rounded-[5px] border transition-colors peer-focus-visible:ring-2 peer-focus-visible:ring-white/40 ${
          checked ? "border-white bg-white text-black" : "border-white/25"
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
