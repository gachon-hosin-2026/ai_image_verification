// 점수 읽는 법 화면 (발표·처음 쓰는 사용자용 설명)
// 1. 점수 방향, 4등급, 각 분석 방법이 무엇을 보는지 짧게 안내
// 2. "실제 점수 계산" 카드: 실제 모드 흐름(딥러닝 점수 + EXIF 가감, FFT·ELA 는 참고, 조작 범위, 의심 영역)을 설명
//    → 숫자는 백엔드 stage1_metadata.py 의 SCORE_DELTA(AI 표시 −15, 카메라 EXIF +5)·stage5_report.py(조작 범위) 기준. 바뀌면 여기도 같이 바꿀 것
// 3. 서버가 Mock 모드(또는 확인 전)면 맨 위에 "지금은 임시 점수" 한 줄 → 설명과 화면 점수가 다른 이유를 알 수 있음
// TODO: 발표 자료가 정리되면 문구를 팀 공식 설명으로 교체
"use client";

import { AudioWaveform, Brain, FileText, Info, Layers } from "lucide-react";
import { motion } from "motion/react";
import { GRADE_INFO, SCOPE_INFO } from "@/lib/grade";
import { isMock } from "@/lib/stages";
import type { Grade, Scope } from "@/lib/types";
import { useHealth } from "@/lib/useHealth";
import { Card, CardFooter, Stage } from "./ui";

const METHODS = [
  {
    title: "딥러닝 시각 패턴",
    icon: Brain,
    text: "AI 모델이 생성형 이미지 특유의 텍스처·경계 왜곡을 보고 실사 확률을 냅니다. 점수의 바탕이 되고, Grad-CAM 으로 어디를 봤는지 보여줍니다.",
  },
  {
    title: "FFT 주파수 분석",
    icon: AudioWaveform,
    text: "이미지를 주파수로 바꿔 고주파 비율·스펙트럼 기울기를 보여줍니다. 넓은 사진 시험에서 AI 구분력이 낮아 판정하지 않고, 실제 모드 점수에는 쓰지 않는 참고 수치입니다.",
  },
  {
    title: "ELA 압축 잔차",
    icon: Layers,
    text: "JPEG 를 다시 저장했을 때 생기는 오차를 비교합니다. 점수에는 넣지 않고, 오차가 한곳에 몰리면 '부분 편집 의심' 판정과 의심 영역 지도에 씁니다.",
  },
  {
    title: "EXIF 메타데이터",
    icon: FileText,
    text: "촬영 기기·AI 생성 표시(C2PA 등)를 봅니다. 카톡·인스타는 EXIF 를 지우므로, 없으면 감점하지 않고 중립 처리합니다.",
  },
];

// 실제 점수 계산 단계 (카드 안 3줄)
const FLOW = [
  { n: "1", title: "딥러닝 점수", text: "실사 확률 × 100 (예: 93% → 93점)" },
  { n: "2", title: "EXIF 가감", text: "AI 생성 표시 −15 · 카메라 촬영 정보 +5 (편집 프로그램 흔적이 없을 때) · 없으면 ±0 (최종 0~100 안에서)" },
  { n: "3", title: "FFT·ELA 는 참고", text: "점수에 넣지 않음 · '참고' 로 표시 · ELA 에 의심 신호가 있으면 노란 점" },
];

// 조작 범위 설명 순서
const SCOPES: Scope[] = ["LIKELY_AUTHENTIC", "LOCAL_EDIT_SUSPECTED", "GLOBAL_AI_GENERATED"];

export function GuideView() {
  const mock = isMock(useHealth().health);
  return (
    <ul className="mt-6 grid grid-cols-1 gap-3 md:grid-cols-2">
      {mock && (
        <li className="flex items-start gap-2.5 rounded-stage bg-inset px-4 py-3 text-[13px] text-muted md:col-span-2">
          <Info size={15} className="mt-px shrink-0" />
          <span>지금 서버는 임시 점수(Mock)로 동작 중이라, 아래 실제 점수 계산과 화면 점수가 다를 수 있습니다.</span>
        </li>
      )}
      <Card wide>
        <Stage minH="min-h-[240px]" className="px-6">
          <div className="w-full max-w-2xl">
            <motion.div
              initial={{ scaleX: 0 }}
              animate={{ scaleX: 1 }}
              transition={{ duration: 1, ease: [0.16, 1, 0.3, 1] }}
              className="h-3 origin-left rounded-full"
              style={{ background: "linear-gradient(90deg, var(--color-danger), var(--color-warning), var(--color-caution), var(--color-safe))" }}
            />
            <div className="mt-2 flex justify-between font-mono text-[12px] text-muted">
              <span>0 · AI 생성</span>
              <span>100 · 실제 촬영</span>
            </div>
            <div className="mt-6 grid grid-cols-2 gap-2 sm:grid-cols-4">
              {(Object.keys(GRADE_INFO) as Grade[]).map((g) => (
                <div key={g} className="rounded-stage bg-inset p-3">
                  <span className="inline-block size-2 rounded-full" style={{ background: GRADE_INFO[g].color }} />
                  <p className="mt-2 text-[13px] font-medium">{GRADE_INFO[g].label}</p>
                  <p className="font-mono text-[11px] text-faint">{GRADE_INFO[g].range}점</p>
                </div>
              ))}
            </div>
          </div>
        </Stage>
        <CardFooter title="점수 방향" sub="높을수록 실제 촬영, 낮을수록 AI 생성 · 55–79점은 편집·재압축 회색지대" />
      </Card>
      <Card wide>
        <Stage minH="min-h-[240px]" className="items-stretch p-5">
          <div className="grid w-full grid-cols-1 gap-4 md:grid-cols-2">
            <div className="flex flex-col gap-2">
              <p className="text-[12px] text-faint">점수 = 딥러닝 점수 + EXIF 가감</p>
              {FLOW.map((f) => (
                <div key={f.n} className="rounded-stage bg-inset p-3">
                  <p className="text-[13px] font-medium">
                    <span className="mr-1.5 font-mono text-faint">{f.n}</span>
                    {f.title}
                  </p>
                  <p className="mt-1 text-[12px] leading-snug text-muted">{f.text}</p>
                </div>
              ))}
              <p className="font-mono text-[11px] text-faint">예: 100 −7 ±0 ±0 −15 = 78</p>
            </div>
            <div className="flex flex-col gap-2">
              <p className="text-[12px] text-faint">조작 범위 (점수와 별도로, 어떤 종류의 조작인지)</p>
              {SCOPES.map((sc) => (
                <div key={sc} className="rounded-stage bg-inset p-3">
                  <p className="flex items-center gap-2 text-[13px] font-medium">
                    <span className="size-2 rounded-full" style={{ background: SCOPE_INFO[sc].color }} />
                    {SCOPE_INFO[sc].label}
                  </p>
                  <p className="mt-1 text-[12px] leading-snug text-muted">{SCOPE_INFO[sc].desc}</p>
                </div>
              ))}
              <p className="text-[11px] leading-snug text-faint">
                부분 편집 의심이면 시각 증거의 [의심 영역] 탭(JPEG 원본이고 표시할 곳이 있을 때)에서 위치를 볼 수 있습니다.
              </p>
            </div>
          </div>
        </Stage>
        <CardFooter title="실제 점수 계산" sub="점수 근거 카드의 '기준 100 + 가감 = 최종 점수' 와 같은 식" />
      </Card>
      {METHODS.map((m, i) => (
        <Card key={m.title}>
          <Stage minH="min-h-[150px]" className="p-5">
            <div className="flex size-full items-end justify-between self-stretch">
              <span className="font-mono text-[40px] leading-none text-faint">0{i + 1}</span>
              <div className="lift flex size-12 items-center justify-center rounded-[14px] bg-chip-on">
                <m.icon size={20} strokeWidth={1.7} />
              </div>
            </div>
          </Stage>
          <CardFooter title={m.title} />
          <p className="px-3 pb-3 text-[13px] leading-relaxed text-muted">{m.text}</p>
        </Card>
      ))}
    </ul>
  );
}
