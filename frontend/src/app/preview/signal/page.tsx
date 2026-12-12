// 시안 비교 페이지 (임시) — /preview/signal
"use client";

import { PreviewShell } from "@/components/preview/PreviewShell";
import { SignalConcept } from "@/components/preview/SignalConcept";

export default function Page() {
  return <PreviewShell current="/preview/signal">{(p) => <SignalConcept {...p} />}</PreviewShell>;
}
