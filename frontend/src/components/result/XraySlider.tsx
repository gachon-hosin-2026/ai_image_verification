// X-Ray 비교 슬라이더 (원본 ↔ 분석 이미지를 겹쳐 놓고 세로선으로 나눠 보기)
// 1. 같은 상자 안에 두 이미지를 똑같은 크기·위치(absolute, object-contain)로 겹침
//    → 아래 = 분석 이미지(ELA·Grad-CAM), 위 = 원본을 clip-path(잘라 보이기)로 왼쪽 pos% 만 보이게 함
//    → 세로선 왼쪽은 원본, 오른쪽은 분석 이미지라서 같은 위치를 바로 비교할 수 있음
// 2. 마우스 드래그·터치는 pointer 이벤트(setPointerCapture: 상자 밖으로 나가도 계속 따라감)로 처리
// 3. 키보드: Tab 으로 들어와 ←/→ 5% 씩, Home/End 로 끝까지 → role="slider" 와 aria-valuenow 로 화면 낭독기도 읽음
// 4. 원본은 브라우저가 EXIF 방향대로 돌려 보여주고, 분석 이미지는 백엔드(Stage 0)가 같은 방향으로 돌려 만듦 → 겹침이 맞음
// 5. Next <Image> 대신 <img> → 이미지 최적화(재인코딩) 없이 백엔드가 만든 픽셀을 그대로 보여줌
"use client";

import { useRef, useState, type KeyboardEvent, type PointerEvent } from "react";

// 키보드 한 번에 움직이는 양 (%)
const STEP = 5;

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

  const onPointerDown = (e: PointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    dragging.current = true;
    moveTo(e.clientX);
  };
  const onPointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (dragging.current) moveTo(e.clientX);
  };
  const stopDrag = () => {
    dragging.current = false;
  };

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const next: Record<string, number> = { ArrowLeft: pos - STEP, ArrowRight: pos + STEP, Home: 0, End: 100 };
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
