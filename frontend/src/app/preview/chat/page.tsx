// 시안 비교 페이지 (임시) — /preview/chat
"use client";

import { PreviewShell } from "@/components/preview/PreviewShell";
import { ChatConcept } from "@/components/preview/ChatConcept";

export default function Page() {
  return <PreviewShell current="/preview/chat">{(p) => <ChatConcept {...p} />}</PreviewShell>;
}
