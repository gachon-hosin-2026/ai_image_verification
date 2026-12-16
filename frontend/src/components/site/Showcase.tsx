// 첫 화면 "이 사진은 안전할까요?" 맞혀 보기 (작동 방식과 정확도 사이)
// 1. 팀이 고른 예전 검사 결과(GET /api/v1/showcase)를 사진 3장(왼쪽 · 가운데 · 오른쪽)으로 보여 줌
//    → 가운데가 가장 크고 양옆은 같은 크기로 작게. 3초마다 한 칸씩 왼쪽으로 밀려 오른쪽 사진이 가운데로 옴
//    → 사진은 서버 결과 폴더에만 있고 목록도 서버 파일(SHOWCASE_FILE)이라 공개 저장소에는 사진이 없음
//    → 목록이 비었거나 서버가 꺼져 있으면 구역 자체를 숨김
// 2. "눌러서 결과 보기" 는 가운데 사진에 마우스를 올리거나 키보드 초점이 갈 때만 보임 (터치 화면은 마우스가 없어서 항상 보임)
//    가운데 사진을 누르면 결과 카드(점수 · 등급 · 판정 문장)가 사진 위에 올라옴 → 결과를 보는 동안은 넘기지 않음
//    카드 아래 [자세히 알아보기] 를 누르면 그 사진의 리포트 화면으로 감 (onDetail → 검사번호로 찾기와 같은 길, 접근 키 필요)
//    양옆 사진을 누르면 그 사진이 가운데로 옴
// 3. 좌우 버튼은 가운데 사진 양옆 테두리에 걸쳐 둠
//    → 사진 위에 마우스가 있거나 안쪽에 키보드 초점이 있으면 넘기지 않음 (사진 사이 빈 곳·좌우 버튼 위는 계속 넘김)
//    → 동작 줄이기 설정이면 자동으로 넘기지 않고 밀리는 움직임도 없음 (버튼으로만 넘김)
// 4. 사진 파일이 지워져 못 불러오면 그 예시는 빼고 계속 돌림
"use client";

import { ArrowRight, ChevronLeft, ChevronRight, X } from "lucide-react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { assetUrl, getShowcase } from "@/lib/api";
import { GRADE_INFO } from "@/lib/grade";
import type { ShowcaseItem } from "@/lib/types";
import { VERDICT } from "@/lib/verdict";

const INTERVAL_MS = 3000;
const SIDE_SCALE = 0.72; // 양옆 사진 크기 (가운데 대비)
const BTN = "absolute top-1/2 z-10 flex size-11 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full bg-white text-navy shadow-[0_4px_14px_rgba(11,18,32,0.25)] outline-none transition-transform hover:scale-105 focus-visible:ring-2 focus-visible:ring-brand/60";

// 지금 가운데(at) 기준으로 i 번째 사진이 놓일 자리: 0 가운데, -1 왼쪽, +1 오른쪽, 그 밖은 숨김
function slot(i: number, at: number, n: number): number {
  let d = (((i - at) % n) + n) % n;
  if (d > n / 2) d -= n;
  return d;
}

export function Showcase({ onDetail }: { onDetail: (analysisId: string) => void }) {
  const reduce = useReducedMotion();
  const [all, setAll] = useState<ShowcaseItem[]>([]);
  const [broken, setBroken] = useState<Set<string>>(new Set());
  const [index, setIndex] = useState(0);
  const [hover, setHover] = useState(false); // 사진 위에 마우스가 있을 때 잠시 멈춤
  const [focus, setFocus] = useState(false); // 안쪽에 키보드 초점이 있을 때 잠시 멈춤
  const [open, setOpen] = useState<string | null>(null); // 결과 카드를 연 사진

  useEffect(() => {
    let alive = true;
    getShowcase()
      .then((items) => alive && setAll(items))
      .catch(() => {}); // 서버가 꺼졌거나 예전 서버(이 API 없음) → 구역을 숨김
    return () => {
      alive = false;
    };
  }, []);

  const items = useMemo(() => all.filter((it) => !broken.has(it.analysis_id)), [all, broken]);
  const n = items.length;
  const at = n ? ((index % n) + n) % n : 0;
  const revealed = n > 0 && open === items[at].analysis_id;
  const running = !reduce && !hover && !focus && !revealed && n > 1;

  useEffect(() => {
    if (!running) return;
    const t = setTimeout(() => setIndex((i) => i + 1), INTERVAL_MS);
    return () => clearTimeout(t);
  }, [running, index]);

  if (n === 0) return null;

  const cur = items[at];
  const g = GRADE_INFO[cur.grade];
  // 넘긴 뒤에는 사진이 커서 밑에서 빠져나가도 mouseleave 가 안 올 수 있음 → 멈춤을 풀고, 마우스가 움직이면 다시 판단
  const go = (i: number) => {
    setIndex(i);
    setOpen(null);
    setHover(false);
  };
  const drop = (id: string) => setBroken((s) => new Set(s).add(id));
  const move = reduce ? { duration: 0 } : { duration: 0.6, ease: [0.22, 1, 0.36, 1] as const };

  return (
    <section id="examples" className="scroll-mt-6 pt-20">
      <div className="mx-auto max-w-6xl px-5 text-center">
        <h2 className="text-[26px] font-bold tracking-[-0.01em] md:text-[34px]">이 사진은 안전할까요?</h2>
        <p className="mt-2 text-[16px] text-muted md:text-[18px]">가운데 사진을 눌러 판정 결과를 확인해 보세요.</p>
      </div>

      <div
        role="region"
        aria-roledescription="carousel"
        aria-label="사진 맞혀 보기"
        className="mt-8"
        onFocus={(e) => e.target.matches(":focus-visible") && setFocus(true)}
        onBlur={(e) => !e.currentTarget.contains(e.relatedTarget as Node | null) && setFocus(false)}
      >
        <div className="relative mx-auto h-[480px] max-w-6xl overflow-hidden md:h-[540px]">
          {items.map((it, i) => {
            const d = slot(i, at, n);
            const center = d === 0;
            const shown = Math.abs(d) <= 1;
            const color = GRADE_INFO[it.grade].color;
            return (
              <motion.div
                key={it.analysis_id}
                className="absolute left-1/2 top-1/2 h-[360px] w-[260px] md:h-[460px] md:w-[360px]"
                style={{ pointerEvents: shown ? "auto" : "none" }}
                initial={false}
                animate={{
                  x: `calc(-50% + ${Math.max(-2, Math.min(2, d)) * 92}%)`,
                  y: "-50%",
                  scale: center ? 1 : SIDE_SCALE,
                  opacity: shown ? (center ? 1 : 0.55) : 0,
                  // 겹침 순서도 같이 움직임 → 위치가 절반쯤 바뀐 순간에 위아래가 바뀜
                  // (바로 바꾸면 옆에서 들어오는 작은 사진이 출발하자마자 큰 가운데 사진 위로 튀어 올라 겹쳐 보임)
                  zIndex: center ? 2 : shown ? 1 : 0,
                }}
                transition={move}
                aria-hidden={!shown}
              >
                <div
                  className={`relative size-full overflow-hidden rounded-[18px] bg-navy ${center ? "shadow-[0_18px_40px_-12px_rgba(11,18,32,0.45)]" : ""}`}
                  onMouseEnter={() => shown && setHover(true)}
                  onMouseMove={() => shown && setHover(true)}
                  onMouseLeave={() => setHover(false)}
                >
                  <button
                    type="button"
                    tabIndex={shown ? 0 : -1}
                    onClick={() => (center ? setOpen(revealed ? null : it.analysis_id) : go(index + d))}
                    aria-label={center ? `${at + 1}번째 사진, 눌러서 판정 결과 ${revealed ? "닫기" : "보기"}` : `${d < 0 ? "이전" : "다음"} 사진으로 이동`}
                    aria-expanded={center ? revealed : undefined}
                    className="group block size-full outline-none focus-visible:ring-4 focus-visible:ring-inset focus-visible:ring-sky/70"
                  >
                    {/* eslint-disable-next-line @next/next/no-img-element -- 백엔드 결과 폴더의 사진이라 next/image 최적화를 쓰지 않음 */}
                    <img
                      src={assetUrl(it.image_url)}
                      alt={center ? "판정을 맞혀 볼 사진" : ""}
                      decoding="async"
                      className="size-full object-cover transition-transform duration-500 group-hover:scale-[1.03]"
                      onError={() => drop(it.analysis_id)}
                    />
                    {center && !revealed && (
                      <span className="absolute inset-x-0 bottom-0 flex justify-center bg-gradient-to-t from-navy/80 to-transparent pb-5 pt-16 opacity-0 transition-opacity duration-200 group-hover:opacity-100 group-focus-visible:opacity-100 [@media(hover:none)]:opacity-100">
                        <span className="rounded-full bg-white px-4 py-2 text-[15px] font-semibold text-navy">눌러서 결과 보기</span>
                      </span>
                    )}
                  </button>

                  <AnimatePresence>
                    {center && revealed && (
                      <motion.div
                        key="result"
                        role="group"
                        aria-label="판정 결과"
                        className="absolute inset-x-3 bottom-3 rounded-[14px] bg-white p-5 text-left md:p-6"
                        initial={reduce ? false : { y: "30%", opacity: 0 }}
                        animate={{ y: 0, opacity: 1 }}
                        exit={reduce ? { opacity: 0, transition: { duration: 0 } } : { y: "30%", opacity: 0 }}
                        transition={{ duration: 0.3, ease: [0.22, 1, 0.36, 1] }}
                      >
                        <button type="button" onClick={() => setOpen(null)} aria-label="결과 닫기" className="absolute right-3 top-3 flex size-8 items-center justify-center rounded-full text-muted outline-none hover:bg-inset focus-visible:ring-2 focus-visible:ring-brand/60">
                          <X size={16} aria-hidden="true" />
                        </button>
                        <p className="flex items-baseline gap-1.5">
                          <span className="text-[48px] font-bold leading-none tracking-[-0.02em] tabular-nums" style={{ color }}>
                            {it.authenticity_score}
                          </span>
                          <span className="text-[16px] text-muted">/ 100점</span>
                        </p>
                        <p className="mt-3">
                          <span className="rounded-[8px] px-2.5 py-1 text-[14px] font-bold" style={{ background: `color-mix(in srgb, ${color} 14%, white)`, color }}>
                            {GRADE_INFO[it.grade].short} · {GRADE_INFO[it.grade].label}
                          </span>
                        </p>
                        <p className="mt-3 text-[17px] font-semibold leading-snug">{VERDICT[it.grade].title}</p>
                        <button
                          type="button"
                          onClick={() => onDetail(it.analysis_id)}
                          className="mt-4 flex h-11 w-full items-center justify-center gap-1.5 rounded-[10px] bg-brand text-[15px] font-semibold text-white outline-none hover:opacity-90 focus-visible:ring-4 focus-visible:ring-brand/30"
                        >
                          자세히 알아보기 <ArrowRight size={16} aria-hidden="true" />
                        </button>
                      </motion.div>
                    )}
                  </AnimatePresence>
                </div>
              </motion.div>
            );
          })}

          {/* 좌우 버튼: 가운데 사진 왼쪽·오른쪽 테두리에 반쯤 걸치게, 세로 가운데, 결과 카드가 열려 있으면 카드를 가려서 숨김 (가운데 사진 너비 260px / md 360px 의 절반 = 130px / 180px) */}
          {n > 1 && !revealed && (
            <>
              <button type="button" onClick={() => go(index - 1)} aria-label="이전 사진" className={`${BTN} left-[calc(50%-130px)] md:left-[calc(50%-180px)]`}>
                <ChevronLeft size={22} aria-hidden="true" />
              </button>
              <button type="button" onClick={() => go(index + 1)} aria-label="다음 사진" className={`${BTN} left-[calc(50%+130px)] md:left-[calc(50%+180px)]`}>
                <ChevronRight size={22} aria-hidden="true" />
              </button>
            </>
          )}
        </div>

        <p className="sr-only" aria-live={running ? "off" : "polite"}>
          {n}장 중 {at + 1}번째 사진{revealed ? `, ${cur.authenticity_score}점 ${g.short}` : ""}
        </p>
      </div>
    </section>
  );
}
