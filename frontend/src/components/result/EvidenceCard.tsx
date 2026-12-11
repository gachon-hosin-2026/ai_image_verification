// 시각 증거 카드 (원본 ↔ ELA 슬라이더 / 원본 ↔ Grad-CAM 슬라이더 / 원본)
// 1. 기본 탭은 ELA 비교 → 세로선을 끌어서 원본과 압축 잔차를 같은 위치에서 비교 (XraySlider)
// 2. 준비 안 된 단계(서버 /health 의 stages 가 false)의 탭은 이미지 대신 "기능 구현 안됨" 안내
//    → 지금은 딥러닝(Grad-CAM)이 AI 모델 연결 전이라 가짜 히트맵을 보여주지 않음
//    → 서버 상태 확인 전에는 ELA 포함 모든 분석 탭을 "확인 중" 으로 가림 (원본 탭은 항상 보임)
// 3. 이미지 주소는 백엔드가 준 /static/results/... 경로에 서버 주소를 붙여서 사용, 오른쪽 아이콘은 지금 탭 이미지를 새 창으로 엶
// 4. [의심 영역] 탭은 서버가 ghost_url 을 줬을 때만 보임 (JPEG 원본만 계산 → PNG·WEBP·예전 기록은 탭 없음, 칠할 곳이 없어도 탭 없음)
//    → 고른 탭이 없어지면(다른 결과로 바뀜) 첫 탭으로 돌아감
// 5. 실제 결과(mock 아님)이고 조작 범위가 "부분 편집 의심"(LOCAL_EDIT_SUSPECTED)이고 [의심 영역] 탭이 있으면 그 탭으로 처음 열림
//    → 점수 카드의 "부분 편집 의심" 과 증거 화면이 바로 이어짐. 탭이 없으면(PNG·칠할 곳 없음 등) 지금처럼 ELA 비교로 열림
//    → Mock 결과는 조작 범위가 가짜라서 ELA 비교로 열림
// 6. 탭 준비 여부는 결과 기준(resultStageReady) → 예전 Mock 기록을 실제 모드 서버에서 열면 Grad-CAM 탭은 "기능 구현 안됨"
//    → mock 은 Home 이 넘겨줌(기록이면 그 기록을 만든 때의 모드), 없으면 지금 서버 모드
"use client";

import { Download } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useState } from "react";
import { assetUrl } from "@/lib/api";
import { isMock, notReadyLabel, resultStageReady } from "@/lib/stages";
import type { AnalysisResult, Health, StageKey } from "@/lib/types";
import { useHealth } from "@/lib/useHealth";
import { ActionButton, Card, CardFooter, Stage } from "../ui";
import { XraySlider } from "./XraySlider";

// 탭 목록
// 1. src = 보여줄 이미지 칸 / stage = 그 이미지를 만드는 단계(없으면 항상 준비됨) / compare = 원본과 겹쳐 비교할지
const TABS: {
  key: string;
  label: string;
  desc: string;
  src: keyof AnalysisResult["visual_artifacts"];
  stage?: StageKey;
  compare: boolean;
}[] = [
  { key: "ela", label: "고친 흔적", desc: "밝게 보이는 곳은 다시 저장할 때 많이 달라진 곳이에요. 고친 부분이 밝게 보일 수 있어요. 오른쪽으로 끌면 원본과 비교돼요.", src: "ela_url", stage: "ela", compare: true },
  {
    key: "ghost",
    label: "의심 부분",
    desc: "색이 진한 곳은 사진의 다른 부분과 저장된 흔적이 달라요. 줄무늬·글자처럼 반복되는 무늬는 편집이 아니어도 칠해질 수 있어요. 확정이 아니라 참고용이에요.",
    src: "ghost_url",
    stage: "ela",
    compare: true,
  },
  { key: "gradcam", label: "AI가 본 곳", desc: "AI 판별 모델이 특히 눈여겨본 곳이에요 (빨갈수록 강함). 사진 가운데 정사각형만 봐요.", src: "gradcam_url", stage: "dl", compare: true },
  { key: "original", label: "원본", desc: "업로드한 이미지 그대로", src: "original_url", compare: false },
];

export function EvidenceCard({ result, mock: mockProp }: { result: AnalysisResult; mock?: boolean }) {
  const { health } = useHealth();
  const mock = mockProp ?? isMock(health);
  const [tabKey, setTabKey] = useState(() => firstTab(result, mock));
  // 이미지 주소가 있는 탭만 (지금은 ghost_url 이 없을 때 [의심 영역] 탭만 빠짐)
  const tabs = TABS.filter((t) => Boolean(result.visual_artifacts[t.src]));
  const tab = tabs.find((t) => t.key === tabKey) ?? tabs[0];
  const ready = resultStageReady(health, tab.stage, mock);
  const originalSrc = assetUrl(result.visual_artifacts.original_url);
  const src = assetUrl(result.visual_artifacts[tab.src] ?? "");
  const shortLabel = tab.label;

  return (
    <Card>
      <Stage className="bg-black/30">
        <AnimatePresence mode="popLayout">
          <motion.div
            key={`${tab.key}-${ready}`}
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.3 }}
            className="absolute inset-0"
          >
            {!ready ? (
              <NotReadyNotice label={shortLabel} health={health} />
            ) : tab.compare ? (
              <XraySlider originalSrc={originalSrc} overlaySrc={src} overlayLabel={shortLabel} />
            ) : (
              // eslint-disable-next-line @next/next/no-img-element -- 백엔드 결과 이미지를 재인코딩 없이 그대로 보여주려고 <img> 사용
              <img src={src} alt={tab.label} className="absolute inset-0 size-full object-contain p-3" />
            )}
          </motion.div>
        </AnimatePresence>
      </Stage>
      <CardFooter
        title={`사진으로 확인하기 · ${tab.label}`}
        sub={ready ? tab.desc : health ? "AI 모델 연결 전이라 아직 표시할 수 없음" : "서버 상태 확인 중"}
        right={
          ready && (
            <a href={src} target="_blank" rel="noreferrer" className="text-muted transition-colors hover:text-text" aria-label="새 창에서 열기">
              <Download size={15} />
            </a>
          )
        }
      />
      <div className="flex gap-1.5">
        {tabs.map((t) => (
          <ActionButton key={t.key} active={tab.key === t.key} onClick={() => setTabKey(t.key)}>
            {t.label}
          </ActionButton>
        ))}
      </div>
    </Card>
  );
}

// 처음 열 탭 고르기
// 1. 실제 결과 + 부분 편집 의심 + 의심 영역 지도가 있으면 "ghost", 아니면 첫 탭(ELA 비교)
// 2. 카드가 결과마다 새로 그려지므로(Home 의 key) 처음 한 번만 정하면 됨
function firstTab(result: AnalysisResult, mock: boolean): string {
  return !mock && result.manipulation_scope === "LOCAL_EDIT_SUSPECTED" && result.visual_artifacts.ghost_url ? "ghost" : TABS[0].key;
}

// 준비 안 된 탭 안내 화면
// 1. 가짜 이미지 대신 이유를 글로 보여줌 → 사용자가 빈 화면을 오류로 오해하지 않음
// 2. 서버 상태 확인 전(health 없음)이면 "확인 중" → 확인되면 준비된 탭은 이미지로 바뀜
function NotReadyNotice({ label, health }: { label: string; health: Health | null }) {
  return (
    <div className="flex size-full flex-col items-center justify-center gap-2 p-6 text-center">
      <span className="rounded-full border border-line px-3 py-1 text-[12px] text-faint">{notReadyLabel(health)}</span>
      <p className="text-[13px] text-muted">
        {health ? `${label} 결과는 AI 모델을 연결한 뒤에 표시됩니다.` : "서버 상태를 확인하는 중입니다."}
      </p>
    </div>
  );
}
