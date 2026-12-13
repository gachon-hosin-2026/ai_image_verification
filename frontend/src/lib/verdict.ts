// 분석 결과를 리포트 화면의 쉬운 말로 바꾸는 코드 (결론 문장, 결과 요약, 탐지 결과 표)
// 1. 백엔드 응답 형식은 그대로 두고 화면에서만 해석함 → 판정 기준은 백엔드(stage4·stage5)와 같은 값을 씀
//    → 딥러닝 실사 확률 구간 0.80 / 0.55 / 0.30 (lib/breakdown.ts 의 dlTierColor 와 같음), 메타데이터 상태 -1 / 0 / +1, 조작 범위
// 2. EXIF 와 C2PA 는 백엔드가 한 줄(breakdown 의 "EXIF 메타데이터")로 보냄 → 설명(detail)에 "C2PA" 가 있으면 C2PA 줄로 나눠서 보여줌
// 3. dlReady 가 false 면(Mock·모델 연결 전) 딥러닝 값으로 문장을 만들지 않음 → 가짜 확률이 근거처럼 보이지 않음
import { hasClassifier } from "./breakdown";
import type { SourceType } from "./sources";
import type { AnalysisResult, Grade, Scope } from "./types";

// 등급별 결론 문장과 해 볼 일
export const VERDICT: Record<Grade, { title: string; todo: string[] }> = {
  SAFE_LIKELY_REAL: {
    title: "실제로 찍은 사진으로 보여요",
    todo: ["처음 올린 곳이나 찍은 사람을 확인하면 더 확실해요."],
  },
  CAUTION_EDITED_OR_RECOMPRESSED: {
    title: "확실하게 말하기 어려워요",
    todo: ["원본 파일을 구할 수 있다면 원본으로 다시 검사해 보세요.", "처음 올린 사람이나 출처를 찾아보세요."],
  },
  WARNING_AI_SUSPECTED: {
    title: "AI로 만든 사진일 수 있어요",
    todo: ["보낸 사람에게 원본을 요청하고, 공유하기 전에 한 번 더 확인하세요."],
  },
  DANGER_HIGHLY_LIKELY_AI: {
    title: "AI로 만든 사진일 가능성이 높아요",
    todo: ["퍼뜨리기 전에 출처를 꼭 확인하세요.", "같은 장면을 찍은 다른 사진이나 기사가 있는지 찾아보세요."],
  },
};

export const SCOPE_TEXT: Record<Scope, string> = {
  LIKELY_AUTHENTIC: "뚜렷한 조작 흔적 없음",
  LOCAL_EDIT_SUSPECTED: "일부 편집 의심",
  GLOBAL_AI_GENERATED: "전체 생성 의심",
};

// 문장·결과 글자의 색 (good 초록 / mid 노랑 / bad 주황 / worst 빨강 / none 회색)
export type Tone = "good" | "mid" | "bad" | "worst" | "none";
export const TONE_COLOR: Record<Tone, string> = {
  good: "var(--color-safe)",
  mid: "var(--color-caution)",
  bad: "var(--color-warning)",
  worst: "var(--color-danger)",
  none: "var(--color-faint)",
};

// 딥러닝 실사 확률 구간
function dlTone(p: number): Tone {
  return p >= 0.8 ? "good" : p >= 0.55 ? "mid" : p >= 0.3 ? "bad" : "worst";
}

// EXIF·C2PA 줄 나누기용 정보
function metaInfo(r: AnalysisResult) {
  const item = r.breakdown.find((b) => b.factor.includes("EXIF")) ?? r.breakdown[3];
  const detail = item?.detail ?? "";
  // "(원래 +5점, 점수 범위 0~100 이라 +0점만 반영)" 같은 덧붙임은 따로 떼어 냄
  const note = detail.match(/\(원래[^)]*\)/)?.[0] ?? "";
  const clean = detail.replace(note, "").trim();
  return {
    delta: item?.delta ?? 0,
    detail: clean,
    capped: note !== "",
    original: Number(note.match(/원래 ([+-]?\d+)점/)?.[1] ?? 0),
    c2pa: clean.startsWith("C2PA"), // C2PA 서명·읽기 결과 (stage1 의 DETAIL_C2PA_*)
    editing: clean.startsWith("편집 프로그램") || clean.startsWith("삼성 갤러리 편집기"), // 편집 흔적 (DETAIL_EDITING, DETAIL_EDITING_CAMERA, DETAIL_SAMSUNG_EDIT)
    samsung: clean.startsWith("삼성 갤러리 편집기"), // 삼성 갤러리 편집기로 저장 (PR #84 의 DETAIL_SAMSUNG_EDIT)
    editingCamera: clean.includes("카메라 촬영 정보는 있지만"),
    empty: clean.startsWith("정보 없음"), // DETAIL_NEUTRAL
  };
}

// 결과 요약의 촬영 정보 문장 (백엔드 stage1_metadata.py 의 DETAIL_* 문구 기준)
function metaSentence(r: AnalysisResult): { tone: Tone; text: string } {
  const meta = r.metrics.meta_status_code;
  const m = metaInfo(r);
  if (meta < 0) return { tone: "worst", text: "파일 안에 AI로 만들었다는 표시가 남아 있어요." };
  if (meta > 0)
    return { tone: "good", text: m.c2pa ? "파일 안에 카메라로 찍었다는 서명(C2PA)이 남아 있어요." : "파일 안에 카메라로 찍은 기록이 남아 있어요." };
  if (m.editingCamera) return { tone: "none", text: "카메라 기록은 있지만 편집 프로그램을 거친 흔적이 있어서 점수에 더하지 않았어요." };
  if (m.samsung) return { tone: "none", text: "삼성 갤러리에서 편집한 흔적이 있어서 촬영 정보는 점수에 더하지 않았어요." };
  if (m.editing) return { tone: "none", text: "편집 프로그램을 거친 사진이라 촬영 정보는 점수에 쓰지 않았어요." };
  if (m.empty) return { tone: "none", text: "촬영 정보가 없어서 사진만 보고 판단했어요." };
  return { tone: "none", text: "촬영 정보는 점수에 쓰지 않고 사진만 보고 판단했어요." };
}

// 결과 요약 (점 색 + 한 문장)
export function summary(r: AnalysisResult, dlReady: boolean): { tone: Tone; text: string }[] {
  const out: { tone: Tone; text: string }[] = [];
  const p = r.metrics.dl_human_prob;
  if (dlReady) {
    const t = dlTone(p);
    out.push({
      tone: t,
      text: {
        good: "사진 자체에서 AI 이미지의 특징이 거의 보이지 않아요.",
        mid: "사진 자체에서 AI 이미지의 특징이 조금 보여요.",
        bad: "사진 자체에서 AI 이미지의 특징이 보여요.",
        worst: "사진 자체에서 AI 이미지의 특징이 강하게 보여요.",
        none: "",
      }[t],
    });
  }
  out.push(metaSentence(r));
  // 메타 분류기가 FFT·ELA 를 함께 보고 점수를 바꿨으면 그 크기 (lib/breakdown.ts 의 hasClassifier)
  if (dlReady && hasClassifier(r.breakdown)) {
    const adj = r.breakdown[1].delta + r.breakdown[2].delta;
    if (adj !== 0)
      out.push({
        tone: adj > 0 ? "good" : "bad",
        text: `주파수(FFT)·압축 흔적(ELA)을 함께 보고 점수를 ${signed(adj)}점 보정했어요.`,
      });
  }
  if (r.manipulation_scope === "LOCAL_EDIT_SUSPECTED")
    out.push({ tone: "bad", text: "사진 일부에서 고친 흔적이 보여요. [의심 영역 지도] 탭에서 위치를 볼 수 있어요." });
  else out.push({ tone: "none", text: "일부만 고친 흔적은 없어요." });
  return out;
}

// 탐지 결과 표 한 줄
export interface EngineRow {
  name: string;
  sub?: string;
  result: string;
  tone: Tone;
  detail?: string;
  score: string; // 점수 반영 칸 ("42", "-15", "±0", "참고")
  signal: boolean; // 의심 신호로 셀지
}

// 점수 가감 글자 (+5 / -15 / ±0)
function signed(n: number): string {
  return n > 0 ? `+${n}` : n < 0 ? `−${Math.abs(n)}` : "±0";
}

// 탐지 결과 표 만들기 (딥러닝 → EXIF → C2PA → ELA → FFT)
export function engineRows(r: AnalysisResult, dlReady: boolean, source?: SourceType): EngineRow[] {
  const p = r.metrics.dl_human_prob;
  const meta = r.metrics.meta_status_code;
  const m = metaInfo(r);
  const rows: EngineRow[] = [];

  // 1. 딥러닝
  if (dlReady) {
    const t = dlTone(p);
    rows.push({
      name: "딥러닝 판별",
      sub: "CLIP ViT-L/14 기반",
      result: { good: "이상 없음", mid: "애매함", bad: "AI 의심", worst: "AI 유력", none: "" }[t],
      tone: t,
      detail: `진짜일 확률 ${Math.round(p * 100)}%`,
      score: String(Math.round(p * 100)),
      signal: p < 0.55,
    });
  } else {
    rows.push({ name: "딥러닝 판별", sub: "CLIP ViT-L/14 기반", result: "연결 전", tone: "none", detail: "AI 판별 모델을 연결하면 표시돼요", score: "—", signal: false });
  }

  // 2·3. EXIF 촬영 정보 · C2PA 서명
  // 1. 백엔드는 둘 중 하나의 결과만 한 줄로 보냄 → 그 결과가 C2PA 면 C2PA 줄에, 아니면 EXIF 줄에 점수를 붙이고 다른 줄은 ±0
  // 점수가 0~100 을 벗어나서 가감점을 일부만 반영했을 때 덧붙이는 말 ("원래 +5점" → 100 위 / "원래 -15점" → 0 아래)
  const capNote = !m.capped ? "" : m.original > 0 ? ` · 100점을 넘지 않게 일부만 반영 (원래 +${m.original})` : ` · 0점 아래로 내려가지 않게 일부만 반영 (원래 −${-m.original})`;
  const c2paText = m.detail.replace(/^C2PA 서명:\s*/, "");
  let exifRow: EngineRow;
  let c2paRow: EngineRow = { name: "C2PA AI 서명", result: "서명 없음", tone: "none", score: "±0", signal: false };
  if (m.c2pa) {
    exifRow = { name: "EXIF 촬영 정보", result: "C2PA 결과로 판단", tone: "none", detail: "서명이 있으면 서명을 먼저 봐요", score: "±0", signal: false };
    c2paRow =
      meta < 0
        ? { name: "C2PA AI 서명", result: "AI 생성 서명 있음", tone: "worst", detail: c2paText + capNote, score: signed(m.delta), signal: true }
        : meta > 0
          ? { name: "C2PA AI 서명", result: "카메라 촬영 서명 있음", tone: "good", detail: c2paText + capNote, score: signed(m.delta), signal: false }
          : { name: "C2PA AI 서명", result: "확인 안 됨", tone: "none", detail: c2paText, score: "±0", signal: false };
  } else if (meta > 0) {
    const cam = m.detail.match(/\(([^)]+)\)/)?.[1];
    exifRow = { name: "EXIF 촬영 정보", result: "카메라 기록 있음", tone: "good", detail: (cam ?? m.detail) + capNote, score: signed(m.delta), signal: false };
  } else if (meta < 0) {
    exifRow = { name: "EXIF 촬영 정보", result: "AI 생성 표시", tone: "worst", detail: m.detail + capNote, score: signed(m.delta), signal: true };
  } else if (m.editing) {
    exifRow = {
      name: "EXIF 촬영 정보",
      result: m.samsung ? "갤러리 편집 흔적" : "편집 프로그램 흔적",
      tone: "none",
      detail: m.samsung
        ? "삼성 갤러리 편집기로 저장됨 · 어떤 편집인지는 알 수 없음"
        : m.editingCamera
          ? "카메라 기록은 있지만 편집 프로그램을 거쳐 더하지 않음"
          : "편집 프로그램으로 저장된 사진",
      score: "±0",
      signal: false,
    };
  } else if (m.empty) {
    exifRow = {
      name: "EXIF 촬영 정보",
      result: "정보 없음",
      tone: "none",
      detail: source === "kakaotalk" ? "카카오톡 수신 사진은 원래 지워짐" : "메신저·SNS를 거치면 흔히 지워져요",
      score: "±0",
      signal: false,
    };
  } else {
    // 읽기 실패, 설명에 AI 도구 이름 언급 등 → 점수에 쓰지 않은 참고 정보
    exifRow = { name: "EXIF 촬영 정보", result: "참고만", tone: "none", detail: m.detail.replace(/\s*\((참고, )?중립( 처리)?\)$/, ""), score: "±0", signal: false };
  }
  rows.push(exifRow, c2paRow);

  // 4. ELA 편집 흔적
  // 메타 분류기가 점수를 냈으면 FFT·ELA 점수 칸에 보정 점수, 아니면 "참고"
  const classifier = dlReady && hasClassifier(r.breakdown);
  const elaScore = classifier ? signed(r.breakdown[2].delta) : "참고";
  const fftScore = classifier ? signed(r.breakdown[1].delta) : "참고";
  const ela = r.breakdown.find((b) => b.factor.includes("ELA"))?.detail ?? "";
  if (r.manipulation_scope === "LOCAL_EDIT_SUSPECTED") {
    rows.push({ name: "ELA 편집 흔적", result: "일부 편집 의심", tone: "bad", detail: "[의심 영역 지도] 탭에서 위치 확인", score: elaScore, signal: true });
  } else if (/무손실/.test(ela)) {
    rows.push({ name: "ELA 편집 흔적", result: classifier ? "편집 판정 어려움" : "참고만", tone: "none", detail: "PNG·WEBP 원본이라 압축 흔적으로 보기 어려움", score: elaScore, signal: false });
  } else {
    rows.push({ name: "ELA 편집 흔적", result: "이상 없음", tone: "good", detail: "일부만 고친 흔적 없음", score: elaScore, signal: false });
  }

  // 5. FFT 주파수 (판정하지 않고 수치만, 메타 분류기가 점수를 냈으면 보정 점수)
  rows.push({ name: "FFT 주파수", result: `고주파 비율 ${r.metrics.fft_hf_ratio.toFixed(4)}`, tone: "none", score: fftScore, signal: false });
  return rows;
}
