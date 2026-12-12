// 시안 비교 페이지 (임시) — /preview/report
"use client";

import { PreviewShell } from "@/components/preview/PreviewShell";
import { ReportConcept } from "@/components/preview/ReportConcept";

export default function Page() {
  return <PreviewShell current="/preview/report">{(p) => <ReportConcept {...p} />}</PreviewShell>;
}
