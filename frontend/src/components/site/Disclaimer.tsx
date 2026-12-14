// 바닥글 "검사 결과는 참고 정보…" 문구 → 누르면 한계와 이용 책임 안내 창
// 1. 브라우저 기본 <dialog>(showModal) 사용 → 초점 가두기·Esc 닫기·뒤 화면 막기를 브라우저가 처리
//    → 바깥(어두운 배경)을 눌러도 닫힘
// 2. 숫자는 서비스 모델(exp023, dl 방식) 실측만 씀. 출처는 Landing.tsx 맨 위 주석과 같음
//    → 생성기별 수치(Halfmoon, DALL·E 3·Firefly): ml/experiments/reports/exp014-023_dl.md
//    → 모델이나 측정이 바뀌면 이 숫자도 같이 바꿀 것
// 3. 책임 문구: 이용자 판단의 책임은 이용자에게 있다고 안내하되, 팀의 고의·중과실까지 면책하지는 않음
//    (그런 면책 조항은 약관규제법상 효력이 없음) → 정식 서비스로 쓰려면 법률 검토가 따로 필요함
"use client";

import { X } from "lucide-react";
import { type ReactNode, useRef } from "react";

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="mt-7">
      <h3 className="text-[17px] font-bold">{title}</h3>
      <ul className="mt-2.5 list-disc space-y-1.5 pl-5 text-[15px] leading-relaxed text-text/85 marker:text-faint">{children}</ul>
    </section>
  );
}

export function Disclaimer({ children }: { children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null);
  return (
    <>
      <button
        type="button"
        onClick={() => ref.current?.showModal()}
        className="rounded-card text-left underline decoration-line underline-offset-4 outline-none hover:text-text hover:decoration-muted focus-visible:ring-2 focus-visible:ring-brand/60"
      >
        {children}
      </button>

      <dialog
        ref={ref}
        aria-labelledby="disclaimer-title"
        onClick={(e) => e.target === e.currentTarget && ref.current?.close()}
        className="m-auto max-h-[85vh] w-[min(680px,calc(100vw-32px))] overflow-y-auto rounded-panel bg-white p-0 text-text backdrop:bg-navy/60"
      >
        <div className="relative px-6 pb-8 pt-7 md:px-9 md:pt-9">
          <button
            type="button"
            onClick={() => ref.current?.close()}
            aria-label="닫기"
            className="absolute right-4 top-4 flex size-10 items-center justify-center rounded-full text-muted outline-none hover:bg-inset focus-visible:ring-2 focus-visible:ring-brand/60"
          >
            <X size={20} aria-hidden="true" />
          </button>

          <h2 id="disclaimer-title" className="pr-10 text-[22px] font-bold tracking-[-0.01em] md:text-[26px]">
            검사 결과의 한계와 이용 책임
          </h2>
          <p className="mt-3 text-[15px] leading-relaxed text-muted">
            이 서비스는 사진에 남은 AI 생성·편집 흔적을 통계적으로 추정하는 참고용 도구입니다. 점수는 &ldquo;실제로 찍은 사진일 가능성&rdquo;에 대한
            모델의 추정치일 뿐, 진짜인지 가짜인지를 증명하지 않습니다.
          </p>

          <Section title="1. 틀릴 수 있는 경우 (실제 측정값)">
            <li>
              <b>진짜 사진을 AI로 오판</b>: 팀원 휴대폰 원본 사진 199장 중 6장(3%), 카카오톡으로 전송한 사진은 5%를 잘못 판정했습니다.
            </li>
            <li>
              <b>AI 사진을 놓침</b>: 학습한 생성기 20종의 AI 사진과 진짜 사진을 섞은 시험 2,934장에서 정확도는 97.9%입니다. 생성기마다 차이가
              있어 Halfmoon 사진은 78.0%만 잡았고, DALL·E 3·Firefly 시험 세트 정확도는 86.8%였습니다.
            </li>
            <li>
              <b>처음 보는 생성기</b>: 학습하지 않은 생성기나 새로 나온 버전은 위 숫자보다 정확도가 낮을 수 있습니다.
            </li>
            <li>
              <b>일부만 고친 사진</b>: AI로 일부만 편집한 사진 257장 중 75%가 80점 이상(안전)으로 통과했습니다. 부분 편집은 특히 잘 놓칩니다.
            </li>
            <li>
              <b>압축·캡처·크기 줄이기</b>: 메신저 전송, 화면 캡처, 크기 조절은 흔적을 지우거나 새로 만들어 같은 사진도 점수가 달라질 수 있습니다.
            </li>
            <li>
              <b>촬영 정보(EXIF)·C2PA 서명</b>: 쉽게 지우거나 꾸며 넣을 수 있습니다. 정보가 없다고 AI 사진인 것도, 있다고 진짜 사진인 것도 아닙니다.
            </li>
          </Section>

          <Section title="2. 결과를 쓸 때 지켜 주세요">
            <li>법적 증거, 수사·재판, 언론 보도, 채용·징계처럼 중요한 결정의 유일한 근거로 쓰지 마세요. 필요하면 전문 감정 기관의 확인을 받으세요.</li>
            <li>검사 결과만으로 특정인이 사진을 조작했다고 단정해 퍼뜨리면 명예훼손 등 법적 분쟁이 생길 수 있습니다.</li>
            <li>다른 사람이 찍었거나 다른 사람이 나온 사진은 올려도 되는지 먼저 확인하세요.</li>
          </Section>

          <Section title="3. 책임">
            <li>
              검사 결과를 근거로 한 판단과 그에 따른 행동(게시, 공유, 신고, 분쟁 등)의 책임은 <b>이용자 본인</b>에게 있습니다.
            </li>
            <li>
              호신팀은 검사 결과의 정확성이나 완전성을 보증하지 않으며, 결과를 이용해 생긴 손해에 대해 책임지지 않습니다. 다만 팀의 고의 또는 중대한
              과실로 생긴 손해는 예외입니다.
            </li>
            <li>이 서비스는 가천대학교 실무프로젝트로 만든 비상업 교육용 서비스이며, 미리 알리지 않고 바뀌거나 중단될 수 있습니다.</li>
          </Section>

          <Section title="4. 올린 사진">
            <li>검사한 사진과 결과는 검사번호로 다시 볼 수 있도록 서버에 저장됩니다.</li>
            <li>모델 학습에는 결과 화면에서 학습 데이터 사용에 동의한 업로드 사진만 씁니다.</li>
          </Section>
        </div>
      </dialog>
    </>
  );
}
