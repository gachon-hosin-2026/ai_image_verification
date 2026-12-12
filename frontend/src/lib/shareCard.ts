// 결과 이미지 카드 만들기 (리포트의 [결과 이미지 저장] 버튼)
// 1. 화면을 캡처하지 않고 Canvas 에 공유용 카드를 따로 그림 → 화면 크기와 상관없이 늘 같은 모양 (세로 1080×1350, 인스타·카톡 미리보기 비율)
// 2. 내용: 서비스 이름 머리 줄 · 날짜 / 검사한 사진 썸네일(작게) + 점수 원 / 등급 · 결론 / 의심 신호 개수 · 조작 범위 / 결과 요약 / 이렇게 해 보세요 / 검사번호 · 참고용 안내
// 3. 색은 globals.css 의 변수 값을 읽어서 씀 → 화면과 같은 색. Canvas 는 var(--…) 를 못 읽어서 실제 색 값으로 바꿈
// 4. 휴대폰(손가락 터치 화면)에서는 공유 창을 열어 카톡 등으로 바로 보냄, 컴퓨터에서는 PNG 파일로 내려받음
// 5. "참고용이며 진위를 확정하지 않음" 문구는 항상 넣음 → 이미지만 돌아다녀도 확정 판정처럼 읽히지 않게
import { APP_NAME, APP_SUB, FILE_PREFIX } from "./brand";
import { GRADE_INFO } from "./grade";
import type { AnalysisResult } from "./types";
import { SCOPE_TEXT, TONE_COLOR, VERDICT, type Tone } from "./verdict";

const W = 1080;
const H = 1350;
const PAD = 72;
const SANS = '"Pretendard Variable", Pretendard, system-ui, sans-serif';
const MONO = "ui-monospace, Consolas, monospace";

export interface CardInput {
  result: AnalysisResult;
  mock: boolean;
  signals: number; // 의심 신호가 나온 항목 수
  total: number; // 전체 항목 수
  lines: { tone: Tone; text: string }[]; // 결과 요약
  photo?: string; // 검사한 사진 주소 (방금 올린 미리보기 또는 서버에 저장된 원본)
}

// "var(--color-safe)" → "#15803d"
function cssColor(v: string): string {
  const m = v.match(/^var\((--[^)]+)\)$/);
  if (!m) return v;
  return getComputedStyle(document.documentElement).getPropertyValue(m[1]).trim() || "#94a3b8";
}

// 색을 흰색과 섞기 (#15803d, 0.14 → 14% 만 남긴 연한 색) — 등급 알약 바탕
function tint(hex: string, k: number): string {
  const n = parseInt(hex.replace("#", ""), 16);
  if (Number.isNaN(n) || hex.length !== 7) return "#eef1f6";
  const mix = (v: number) => Math.round(v * k + 255 * (1 - k));
  return `rgb(${mix(n >> 16)}, ${mix((n >> 8) & 255)}, ${mix(n & 255)})`;
}

// 한 글자씩 넣어 보며 폭을 넘으면 줄바꿈 (한글은 띄어쓰기 단위로 먼저 시도)
function wrap(ctx: CanvasRenderingContext2D, text: string, width: number): string[] {
  const out: string[] = [];
  let line = "";
  for (const word of text.split(" ")) {
    const next = line ? `${line} ${word}` : word;
    if (ctx.measureText(next).width <= width) {
      line = next;
      continue;
    }
    if (line) out.push(line);
    // 한 단어가 너무 길면 글자 단위로 자름
    line = "";
    for (const ch of word) {
      if (ctx.measureText(line + ch).width > width && line) {
        out.push(line);
        line = ch;
      } else line += ch;
    }
  }
  if (line) out.push(line);
  return out;
}

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
}

function loadImage(src: string): Promise<HTMLImageElement | null> {
  return new Promise((resolve) => {
    const img = new Image();
    // 다른 주소(백엔드를 따로 둔 경우)의 사진은 CORS 로 받음 → 허용 안 되면 사진 없이 그림 (그대로 그리면 캔버스를 저장할 수 없게 됨)
    if (!src.startsWith("blob:") && !src.startsWith("data:") && new URL(src, location.href).origin !== location.origin) img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = src;
  });
}

function today(): string {
  const d = new Date();
  return `${d.getFullYear()}.${String(d.getMonth() + 1).padStart(2, "0")}.${String(d.getDate()).padStart(2, "0")}`;
}

export async function drawCard(c: CardInput): Promise<Blob> {
  await document.fonts.ready;
  const { result: r, mock } = c;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("이 브라우저에서는 이미지를 만들 수 없어요.");

  const navy = cssColor("var(--color-navy)");
  const text = cssColor("var(--color-text)");
  const muted = cssColor("var(--color-muted)");
  const line = cssColor("var(--color-line)");
  const sky = cssColor("var(--color-sky)");
  const g = GRADE_INFO[r.grade];
  const color = cssColor(mock ? "var(--color-faint)" : g.color);

  // 바탕
  ctx.fillStyle = cssColor("var(--color-bg)");
  ctx.fillRect(0, 0, W, H);

  // 머리 줄 (남색)
  ctx.fillStyle = navy;
  ctx.fillRect(0, 0, W, 132);
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#fff";
  ctx.font = `800 52px ${SANS}`;
  ctx.fillText(APP_NAME, PAD, 68);
  const nameW = ctx.measureText(APP_NAME).width;
  ctx.fillStyle = sky;
  ctx.font = `500 30px ${SANS}`;
  ctx.fillText(APP_SUB, PAD + nameW + 22, 70);
  ctx.fillStyle = "rgba(255,255,255,0.7)";
  ctx.textAlign = "right";
  ctx.fillText(`${today()} 검사`, W - PAD, 70);
  ctx.textAlign = "left";

  // 흰 카드
  const cx = 40;
  const cy = 172;
  const cw = W - 80;
  const ch = H - cy - 40;
  ctx.fillStyle = "#fff";
  roundRect(ctx, cx, cy, cw, ch, 28);
  ctx.fill();
  ctx.strokeStyle = line;
  ctx.lineWidth = 2;
  ctx.stroke();

  // 사진 썸네일 + 점수 원
  const top = cy + 56;
  const ring = 130; // 반지름
  const img = c.photo ? await loadImage(c.photo) : null;
  let ringX = W / 2;
  if (img) {
    const s = 260;
    const ix = PAD + 20;
    ctx.save();
    roundRect(ctx, ix, top, s, s, 20);
    ctx.clip();
    // 가운데를 정사각형으로 잘라 넣음
    const side = Math.min(img.width, img.height);
    ctx.drawImage(img, (img.width - side) / 2, (img.height - side) / 2, side, side, ix, top, s, s);
    ctx.restore();
    roundRect(ctx, ix, top, s, s, 20);
    ctx.strokeStyle = line;
    ctx.stroke();
    ringX = ix + s + 80 + ring + 20;
  }
  const ringY = top + 130;
  ctx.lineWidth = 30;
  ctx.lineCap = "round";
  ctx.strokeStyle = "#e5e9f0";
  ctx.beginPath();
  ctx.arc(ringX, ringY, ring - 15, 0, Math.PI * 2);
  ctx.stroke();
  ctx.strokeStyle = color;
  ctx.beginPath();
  ctx.arc(ringX, ringY, ring - 15, -Math.PI / 2, -Math.PI / 2 + (Math.PI * 2 * Math.max(r.authenticity_score, 0.5)) / 100);
  ctx.stroke();
  ctx.textAlign = "center";
  ctx.fillStyle = text;
  ctx.font = `800 92px ${SANS}`;
  ctx.fillText(String(r.authenticity_score), ringX, ringY - 8);
  ctx.fillStyle = muted;
  ctx.font = `500 30px ${SANS}`;
  ctx.fillText("/ 100", ringX, ringY + 54);
  ctx.textAlign = "left";

  // 등급 알약 + 의심 신호
  let y = top + 260 + 64;
  const pill = mock ? "임시" : g.short;
  ctx.font = `700 34px ${SANS}`;
  const pw = ctx.measureText(pill).width + 40;
  ctx.fillStyle = tint(color, 0.14);
  roundRect(ctx, PAD, y - 28, pw, 56, 12);
  ctx.fill();
  ctx.fillStyle = color;
  ctx.fillText(pill, PAD + 20, y + 1);
  ctx.fillStyle = muted;
  ctx.font = `500 30px ${SANS}`;
  const sig = c.signals > 0 ? `${c.total}개 항목 중 ${c.signals}개에서 의심 신호` : `${c.total}개 항목에서 뚜렷한 의심 신호 없음`;
  ctx.fillText(sig, PAD + pw + 22, y + 1);

  // 결론
  y += 80;
  ctx.fillStyle = text;
  ctx.font = `800 62px ${SANS}`;
  const title = mock ? "AI 판별 모델 연결 전 (임시 결과)" : VERDICT[r.grade].title;
  for (const l of wrap(ctx, title, W - PAD * 2)) {
    ctx.fillText(l, PAD, y);
    y += 78;
  }
  ctx.fillStyle = muted;
  ctx.font = `500 30px ${SANS}`;
  ctx.fillText(`조작 범위: ${SCOPE_TEXT[r.manipulation_scope]}`, PAD, y - 10);

  // 구분선
  y += 40;
  ctx.fillStyle = line;
  ctx.fillRect(PAD, y, W - PAD * 2, 2);

  // 결과 요약
  y += 52;
  ctx.font = `500 32px ${SANS}`;
  const lines = mock ? [{ tone: "none" as Tone, text: "점수는 화면 확인용 임시 값이에요. 판단에 쓰지 마세요." }] : c.lines;
  for (const s of lines) {
    ctx.fillStyle = cssColor(mock ? TONE_COLOR.none : TONE_COLOR[s.tone]);
    ctx.beginPath();
    ctx.arc(PAD + 9, y + 1, 9, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = text;
    // 이미지에는 탭이 없으니 "[의심 영역 지도] 탭에서 …" 안내는 뺌
    for (const l of wrap(ctx, s.text.replace(/\s*\[의심 영역 지도\].*$/, ""), W - PAD * 2 - 40)) {
      ctx.fillText(l, PAD + 40, y);
      y += 46;
    }
    y += 14;
  }

  // 이렇게 해 보세요 (연한 파란 상자, 검사번호 바로 위에 붙임) — 임시 결과면 넣지 않음
  const by = cy + ch - 92;
  if (!mock) {
    ctx.font = `500 30px ${SANS}`;
    const todo = VERDICT[r.grade].todo.flatMap((t) => wrap(ctx, t, W - PAD * 2 - 72));
    const bh = 88 + todo.length * 42;
    const bt = Math.min(y + 6, by - 48 - bh); // 요약 바로 아래, 검사번호와는 겹치지 않게
    ctx.fillStyle = cssColor("var(--color-brand-soft)");
    roundRect(ctx, PAD, bt, W - PAD * 2, bh, 20);
    ctx.fill();
    ctx.fillStyle = text;
    ctx.font = `700 32px ${SANS}`;
    ctx.fillText("이렇게 해 보세요", PAD + 36, bt + 46);
    ctx.font = `500 30px ${SANS}`;
    todo.forEach((t, i) => ctx.fillText(t, PAD + 36, bt + 96 + i * 42));
  }

  // 아래: 검사번호 + 안내 (카드 아래쪽에 붙임)
  ctx.fillStyle = muted;
  ctx.font = `500 24px ${SANS}`;
  ctx.fillText("검사번호", PAD, by);
  const lw = ctx.measureText("검사번호 ").width;
  ctx.font = `500 24px ${MONO}`;
  ctx.fillText(r.analysis_id, PAD + lw, by);
  ctx.font = `500 26px ${SANS}`;
  ctx.fillText("검사 결과는 판단을 돕는 참고 정보이며 진위를 확정하지 않습니다.", PAD, by + 44);

  return new Promise((resolve, reject) =>
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("이미지를 만들지 못했어요."))), "image/png"),
  );
}

// 카드를 만들어 휴대폰이면 공유 창, 컴퓨터면 파일 내려받기
export async function saveCard(c: CardInput): Promise<"shared" | "saved" | "cancelled"> {
  const blob = await drawCard(c);
  const name = `${FILE_PREFIX}_검사결과_${c.result.analysis_id.slice(0, 8)}.png`;
  const file = new File([blob], name, { type: "image/png" });
  const touch = window.matchMedia("(pointer: coarse)").matches;
  if (touch && navigator.canShare?.({ files: [file] })) {
    try {
      await navigator.share({ files: [file], title: `${APP_NAME} 검사 결과` });
      return "shared";
    } catch (e) {
      if ((e as Error).name === "AbortError") return "cancelled";
      // 공유가 막히면 아래 내려받기로
    }
  }
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  return "saved";
}
