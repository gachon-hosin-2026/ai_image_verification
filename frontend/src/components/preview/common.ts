// 시안 세 개가 같이 쓰는 문장·사진 목록 (임시)
// 1. 결론·판단 이유·해 볼 일은 본 화면 요약 카드(SummaryCard)와 같은 문장을 씀 → 시안끼리 내용 차이 없이 모양만 비교
import { assetUrl } from "@/lib/api";
import { GRADE_INFO } from "@/lib/grade";
import type { AnalysisResult } from "@/lib/types";
import { VERDICT, reasons } from "../result/SummaryCard";

export const NOTICE = "이 결과는 참고용이에요. 이것만으로 진짜·가짜를 단정하지 마세요.";

export function plain(r: AnalysisResult) {
  const v = VERDICT[r.grade];
  const g = GRADE_INFO[r.grade];
  return {
    title: v.title,
    sub: v.sub,
    icon: v.icon,
    todo: v.todo,
    reasons: reasons(r, true).map((t) => t.replace("아래 사진의 ", "사진의 ")),
    short: g.short,
    color: g.color,
    score: r.authenticity_score,
  };
}

export type PhotoView = { id: string; label: string; desc: string; url: string };

// 볼 수 있는 사진 목록 (원본 → 의심 부분 → 고친 흔적 → AI가 본 곳)
export function photoViews(r: AnalysisResult): PhotoView[] {
  const a = r.visual_artifacts;
  const list: PhotoView[] = [{ id: "orig", label: "원본", desc: "올린 사진 그대로예요.", url: a.original_url }];
  if (a.ghost_url) list.push({ id: "ghost", label: "의심 부분", desc: "고친 것으로 의심되는 곳을 표시했어요.", url: a.ghost_url });
  list.push({ id: "ela", label: "고친 흔적", desc: "밝게 보이는 곳일수록 다시 저장되거나 고쳐졌을 수 있어요.", url: a.ela_url });
  list.push({ id: "cam", label: "AI가 본 곳", desc: "판별할 때 AI가 눈여겨본 곳이 붉게 보여요.", url: a.gradcam_url });
  return list.map((v) => ({ ...v, url: assetUrl(v.url) }));
}

// 감정 번호·날짜 (보여주기용)
export function docNo(r: AnalysisResult) {
  return r.analysis_id.replace(/[^0-9a-z]/gi, "").slice(0, 8).toUpperCase();
}
export function today() {
  const d = new Date();
  return `${d.getFullYear()}. ${d.getMonth() + 1}. ${d.getDate()}.`;
}
