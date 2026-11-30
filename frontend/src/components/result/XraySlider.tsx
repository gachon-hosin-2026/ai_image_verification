// X-Ray 비교 슬라이더 (원본 ↔ 분석 이미지를 겹쳐 놓고 세로선으로 나눠 보기)
// 1. 같은 상자 안에 두 이미지를 똑같은 크기·위치(absolute, object-contain)로 겹침
//    → 아래 = 분석 이미지(ELA·Grad-CAM), 위 = 원본을 clip-path(잘라 보이기)로 왼쪽 pos% 만 보이게 함
//    → 세로선 왼쪽은 원본, 오른쪽은 분석 이미지라서 같은 위치를 바로 비교할 수 있음
// 2. 마우스 드래그·터치는 pointer 이벤트(setPointerCapture: 상자 밖으로 나가도 계속 따라감)로 처리
// 3. 키보드: Tab 으로 들어와 ←/→ 5% 씩, PageUp/PageDown 20% 씩, Home/End 로 끝까지 → role="slider" 와 aria-valuenow 로 화면 낭독기도 읽음
// 4. 원본은 브라우저가 EXIF 방향대로 돌려 보여주고, 분석 이미지는 백엔드가 같은 방향으로 맞춰 저장함 → 겹침이 맞음
//    (ELA 는 파일에 저장된 방향으로 계산한 뒤 이미지만 화면 방향으로 돌림, Grad-CAM 은 Stage 0 이 돌린 이미지로 만듦)
// 5. Next <Image> 대신 <img> → 이미지 최적화(재인코딩) 없이 백엔드가 만든 픽셀을 그대로 보여줌
"use client";

import { useRef, useState, type KeyboardEvent, type PointerEvent } from "react";

// 키보드 한 번에 움직이는 양 (%)
// 1. 화살표 5%, PageUp/PageDown 20% → 작게·크게 두 단계 (WAI-ARIA 슬라이더 권장 키)
const STEP = 5;
const PAGE_STEP = 20;

// 0~100 사이로 자르기
function clamp(v: number): number {
  return Math.min(100, Math.max(0, v));
}

export function XraySlider({ originalSrc, overlaySrc, overlayLabel }: { originalSrc: string; overlaySrc: string; overlayLabel: string }) {
  const [pos, setPos] = useState(50);
  const boxRef = useRef<HTMLDivElement>(null);
  const dragging = useRef(false);

  // 화면 x 좌표 → 상자 안 위치(%)
  // 1. 상자 왼쪽 끝 0%, 오른쪽 끝 100% → 이미지 두 장이 같은 상자를 쓰므로 선과 자르는 위치가 항상 같음
  const moveTo = (clientX: number) => {
    const rect = boxRef.current?.getBoundingClientRect();
    if (!rect || rect.width === 0) return;
    setPos(clamp(((clientX - rect.left) / rect.width) * 100));
  };

  // 누르기 시작 (마우스·터치·펜 공통)
  // 1. setPointerCapture → 손가락·마우스가 상자 밖으로 나가도 계속 이 상자가 움직임을 받음
  // 2. 누른 위치로 바로 선을 옮김 → 끌지 않고 한 번 눌러도 이동
  const onPointerDown = (e: PointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    dragging.current = true;
    moveTo(e.clientX);
  };

  // 누른 채로 움직임
  // 1. 누르고 있을 때만 선을 따라 옮김 → 그냥 마우스를 올려 지나갈 때는 움직이지 않음
  const onPointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (dragging.current) moveTo(e.clientX);
  };

  // 손을 뗌·취소됨 (pointerup / pointercancel)
  // 1. 끄는 중 표시만 끔 → 선은 마지막 위치에 남음
  const stopDrag = () => {
    dragging.current = false;
  };

  // 키보드 조작
  // 1. ←/→ 5%, PageDown/PageUp 20%, Home/End 끝까지 → 0~100 으로 자름
  // 2. 처리한 키는 preventDefault → 화살표·PageUp 으로 페이지가 스크롤되지 않음
  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const next: Record<string, number> = {
      ArrowLeft: pos - STEP,
      ArrowRight: pos + STEP,
      PageDown: pos - PAGE_STEP,
      PageUp: pos + PAGE_STEP,
      Home: 0,
      End: 100,
    };
    if (e.key in next) {
      e.preventDefault();
      setPos(clamp(next[e.key]));
    }
  };

  return (
    <div
      ref={boxRef}
      role="slider"
      tabIndex={0}
      aria-label={`원본과 ${overlayLabel} 비교 위치`}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(pos)}
      aria-valuetext={`왼쪽 원본 ${Math.round(pos)}%`}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={stopDrag}
      onPointerCancel={stopDrag}
      onKeyDown={onKeyDown}
      className="absolute inset-0 cursor-ew-resize touch-none select-none outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-white/40"
    >
      {/* eslint-disable-next-line @next/next/no-img-element -- 백엔드 결과 이미지를 재인코딩 없이 그대로 보여주려고 <img> 사용 */}
      <img src={overlaySrc} alt={overlayLabel} draggable={false} className="pointer-events-none absolute inset-0 size-full object-contain p-3" />
      {/* eslint-disable-next-line @next/next/no-img-element -- 위와 같은 이유 */}
      <img
        src={originalSrc}
        alt="원본"
        draggable={false}
        className="pointer-events-none absolute inset-0 size-full object-contain p-3"
        style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }}
      />

      {/* 가운데 세로선 + 손잡이 */}
      <div className="pointer-events-none absolute inset-y-0 w-px -translate-x-1/2 bg-white/80" style={{ left: `${pos}%` }}>
        <div className="absolute left-1/2 top-1/2 flex size-8 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-white/70 bg-black/60 font-mono text-[11px] text-white">
          ↔
        </div>
      </div>

      {/* 양쪽 이름표 */}
      <span className="pointer-events-none absolute left-4 top-4 rounded-full bg-black/60 px-2 py-0.5 text-[11px] text-white">원본</span>
      <span className="pointer-events-none absolute right-4 top-4 rounded-full bg-black/60 px-2 py-0.5 text-[11px] text-white">{overlayLabel}</span>
    </div>
  );
}
