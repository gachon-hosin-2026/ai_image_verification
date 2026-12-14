// 첫 화면 (남색 윗부분 제목 → 검사 패널 → 4개 검사 엔진 → 사진 맞혀 보기(Showcase.tsx) → 정확도 → 바닥글)
// 1. 검사 패널(UploadPanel)은 남색 윗부분에 반쯤 걸쳐 보이게 위로 끌어올림
// 2. 작동 방식(id="how")·정확도(id="accuracy") 구역은 머리 줄 메뉴로 바로 스크롤
// 3. 정확도 숫자는 서비스 모델(exp023) 측정 그대로
//    → 97.9%: ml/experiments/reports/exp014-023_dl.md (OpenFake core, 학습에 안 쓴 사진)
//    → 3%·5%: ml/experiments/eval/newtest_exp023.csv (팀원 새 폰 사진, 학습에 안 씀, dl 방식)
//    → 75%: SAGI-D 부분 편집 시험 (태연, exp023 dl 방식)
//    → 모델을 바꾸면 이 숫자도 새 측정 기준으로 같이 바꿀 것
import type { ReactNode } from "react";
import { Disclaimer } from "./Disclaimer";

export function Hero({ children }: { children: ReactNode }) {
  return (
    <section>
      <div className="bg-navy px-5 pb-28 pt-14 text-center text-white md:pb-32 md:pt-20">
        <h1 className="text-[34px] font-extrabold leading-[1.25] tracking-[-0.02em] md:text-[58px]">
          이거 진짜예요?
          <br />
          사진 속 AI 흔적을 탐지합니다
        </h1>
        <p className="mx-auto mt-5 max-w-2xl text-[16px] leading-relaxed text-white/80 md:text-[20px]">
          4개 검사 엔진이 한 장의 사진을 함께 살펴보고, 판정과 근거를 리포트로 보여 드려요.
        </p>
      </div>
      <div className="mx-auto -mt-20 max-w-4xl px-4 md:-mt-[70px]">{children}</div>
    </section>
  );
}

const ENGINES = [
  { n: "01", name: "딥러닝 판별", desc: "사진 전체의 질감과 경계를 봐요. 촬영 정보가 지워져도 픽셀만으로 판단해요.", role: "점수의 기준" },
  { n: "02", name: "촬영 정보 · AI 서명", desc: "EXIF 카메라 기록과 C2PA AI 생성 서명을 확인해요. 남아 있으면 가장 확실한 근거예요.", role: "+5 / −15 가감" },
  { n: "03", name: "편집 흔적 (ELA)", desc: "다시 압축했을 때의 오차로 사진 일부만 고친 위치를 지도로 보여 줘요.", role: "참고" },
  { n: "04", name: "주파수 분석 (FFT)", desc: "사진을 주파수로 바꿔 고주파 분포를 수치로 보여 줘요.", role: "참고" },
];

export function Engines() {
  return (
    <section id="how" className="mx-auto max-w-6xl scroll-mt-6 px-5 pt-20">
      <h2 className="text-[26px] font-bold tracking-[-0.01em] md:text-[34px]">4개 검사 엔진이 함께 봅니다</h2>
      <p className="mt-2 text-[16px] text-muted md:text-[18px]">하나만 보면 그 방법의 약점에 속아요. 서로 다른 신호를 모아 판정합니다.</p>
      <ul className="mt-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {ENGINES.map((e) => (
          <li key={e.n} className="flex flex-col rounded-[14px] border border-line bg-white p-6">
            <p className="font-mono text-[14px] tracking-wider text-brand">ENGINE {e.n}</p>
            <p className="mt-3 text-[19px] font-bold">{e.name}</p>
            <p className="mt-3 flex-1 text-[15px] leading-relaxed text-muted">{e.desc}</p>
            <p className={`mt-6 text-[14px] font-semibold ${e.role === "참고" ? "text-muted" : "text-text"}`}>{e.role}</p>
          </li>
        ))}
      </ul>
    </section>
  );
}

const STATS = [
  { value: "97.9%", label: "최신 생성기 사진 정확도", sub: "OpenFake 2,934장 · GPT\u00a0Image · Nano\u00a0Banana 등 생성기 20종", warn: false },
  { value: "3%", label: "진짜 사진 오판 (원본)", sub: "팀원 폰 사진 199장 중 6장 · 카톡본은 5%", warn: false },
  { value: "75%", label: "일부만 고친 사진 통과 (한계)", sub: "AI로 일부만 편집한 사진 257장 중 80점 이상", warn: true },
];

export function Accuracy() {
  return (
    <section id="accuracy" className="mx-auto max-w-6xl scroll-mt-6 px-5 pt-20">
      <h2 className="text-[26px] font-bold tracking-[-0.01em] md:text-[34px]">정확도는 측정해서 공개합니다</h2>
      <p className="mt-2 text-[16px] text-muted md:text-[18px]">학습에 쓰지 않은 사진으로 시험한 결과예요. 약한 부분도 함께 적어요.</p>
      <ul className="mt-8 grid gap-4 md:grid-cols-3">
        {STATS.map((s) => (
          <li key={s.label} className="rounded-[14px] border border-line bg-white p-7">
            <p className={`text-[44px] font-bold leading-none tracking-[-0.02em] md:text-[52px] ${s.warn ? "text-warning" : "text-text"}`}>{s.value}</p>
            <p className="mt-5 text-[18px] font-medium">{s.label}</p>
            <p className="mt-2 text-[15px] text-muted">{s.sub}</p>
          </li>
        ))}
      </ul>
    </section>
  );
}

export function Footer() {
  return (
    <footer className="mx-auto mt-20 max-w-6xl px-5 pb-12">
      <div className="flex flex-col gap-2 border-t border-line pt-8 text-[14px] text-muted md:flex-row md:justify-between">
        <div>
          <Disclaimer>검사 결과는 판단을 돕는 참고 정보이며 사진의 진위를 확정하지 않습니다.</Disclaimer>
        </div>
        <p>호신팀 · 가천대학교 실무프로젝트</p>
      </div>
    </footer>
  );
}
