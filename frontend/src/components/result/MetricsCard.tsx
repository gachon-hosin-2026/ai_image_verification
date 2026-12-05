// 세부 지표 카드 (딥러닝·FFT·ELA·EXIF 원시 수치)
// 1. 발표·디버깅용으로 백엔드 metrics 값을 그대로 보여주고, 각 수치 아래에 한 줄 뜻풀이를 붙임
// 2. 준비 안 된 단계(서버 /health 의 stages 가 false)의 수치는 숫자 대신 "구현 안됨" → 가짜 값을 실제 수치로 오해하지 않게
// 3. 준비 여부는 결과 기준(resultStageReady) → 예전 Mock 기록을 실제 모드 서버에서 열면 실사 확률은 "구현 안됨"
//    → mock 은 Home 이 넘겨줌(기록이면 그 기록을 만든 때의 모드), 없으면 지금 서버 모드
// TODO: AI 팀이 각 지표의 정상 범위를 정하면, 범위를 벗어난 값에 색을 입히기
"use client";

import { isMock, notReadyLabel, resultStageReady } from "@/lib/stages";
import type { AnalysisResult, StageKey } from "@/lib/types";
import { useHealth } from "@/lib/useHealth";
import { Card, CardFooter, Stage } from "../ui";

// 표시할 수치 목록
// 1. stage = 이 수치를 만드는 분석 단계 → 준비 여부 확인에 씀 / desc = 수치 아래 한 줄 설명
const ROWS: { key: keyof AnalysisResult["metrics"]; label: string; group: string; stage: StageKey; digits: number; desc: string }[] = [
  { key: "dl_human_prob", label: "실사 확률", group: "딥러닝", stage: "dl", digits: 2, desc: "AI 모델이 본 실제 촬영 가능성 (높을수록 실사)" },
  { key: "fft_hf_ratio", label: "고주파 비율", group: "FFT", stage: "fft", digits: 3, desc: "전체 주파수 중 고주파 에너지의 비율" },
  { key: "fft_slope", label: "스펙트럼 기울기", group: "FFT", stage: "fft", digits: 2, desc: "주파수가 높아질수록 세기가 줄어드는 정도" },
  { key: "ela_mean", label: "잔차 평균", group: "ELA", stage: "ela", digits: 1, desc: "다시 압축했을 때 달라진 정도의 평균 (0~255)" },
  { key: "ela_std", label: "잔차 표준편차", group: "ELA", stage: "ela", digits: 1, desc: "달라진 정도가 얼마나 들쭉날쭉한지" },
  { key: "ela_top5_concentration", label: "상위 5% 집중도", group: "ELA", stage: "ela", digits: 2, desc: "잔차가 한곳에 몰릴수록 1, 고르면 0" },
  { key: "meta_status_code", label: "메타데이터 상태", group: "EXIF", stage: "exif", digits: 0, desc: "-1 AI 흔적 · 0 중립 · +1 카메라 정보" },
];

// 메타데이터 상태 숫자 → 부호 붙인 글자 ("+1" / "0" / "-1")
// 1. +1 에도 부호를 붙임 → 카메라 정보(가점)라는 게 바로 보임
function metaSign(code: number): string {
  return code > 0 ? `+${code}` : `${code}`;
}

// 메타데이터 상태 숫자 → 뜻 ("카메라 정보" / "중립" / "AI 흔적")
// 1. 백엔드 Stage 1 의 meta_status_code 규칙(-1 / 0 / +1)과 같음 → 숫자만 보고 헷갈리지 않게
function metaMeaning(code: number): string {
  if (code > 0) return "카메라 정보";
  if (code < 0) return "AI 흔적";
  return "중립";
}

export function MetricsCard({ result, mock: mockProp }: { result: AnalysisResult; mock?: boolean }) {
  const { health } = useHealth();
  const mock = mockProp ?? isMock(health);
  const m = result.metrics;
  return (
    <Card>
      <Stage className="items-stretch p-5">
        <div className="grid w-full grid-cols-2 content-center gap-2">
          {ROWS.map((r) => {
            const ready = resultStageReady(health, r.stage, mock);
            const isDl = r.key === "dl_human_prob";
            return (
              <div key={r.key} className={`rounded-stage bg-inset p-3.5 ${isDl ? "col-span-2" : ""}`}>
                <p className="text-[11px] text-faint">{r.group}</p>
                <p className="mt-0.5 text-[12px] text-muted">{r.label}</p>
                {ready && r.key === "meta_status_code" ? (
                  <p className="mt-2 leading-none">
                    <span className="font-mono text-[22px] tracking-tight">{metaSign(m.meta_status_code)}</span>
                    <span className="ml-1.5 text-[13px] text-muted">{metaMeaning(m.meta_status_code)}</span>
                  </p>
                ) : ready ? (
                  <p className="mt-2 font-mono text-[22px] leading-none tracking-tight">
                    {isDl ? `${Math.round(m.dl_human_prob * 100)}%` : m[r.key].toFixed(r.digits)}
                  </p>
                ) : (
                  <p className="mt-2 text-[15px] leading-[22px] text-faint">{notReadyLabel(health, true)}</p>
                )}
                {isDl && ready && (
                  <div className="mt-3 h-1 overflow-hidden rounded-full bg-white/[0.06]">
                    <div className="h-full rounded-full bg-white" style={{ width: `${m.dl_human_prob * 100}%` }} />
                  </div>
                )}
                <p className="mt-1.5 text-[11px] leading-snug text-faint">{r.desc}</p>
              </div>
            );
          })}
        </div>
      </Stage>
      <CardFooter title="세부 지표" sub="분석 엔진이 계산한 원시 수치" />
    </Card>
  );
}
