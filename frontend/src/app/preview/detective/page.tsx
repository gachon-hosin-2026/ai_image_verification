// 시안 비교 페이지 (임시) — /preview/detective
"use client";

import { PreviewShell } from "@/components/preview/PreviewShell";
import { DetectiveConcept } from "@/components/preview/DetectiveConcept";

export default function Page() {
  return <PreviewShell current="/preview/detective">{(p) => <DetectiveConcept {...p} />}</PreviewShell>;
}
