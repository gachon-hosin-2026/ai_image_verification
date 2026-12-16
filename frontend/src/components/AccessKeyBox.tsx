// 접근 키 입력칸
// 1. Home의 401 오류 알림 아래에서 씀 (highlight) → 키가 저장돼 있어도 항상 입력칸을 보여줌
// 2. highlight 없이 쓰면 저장된 키는 끝 4자리와 변경 버튼으로 보여줌 → 지금은 이렇게 쓰는 곳 없음
// 3. 입력한 키는 이 브라우저에만 저장됨 (lib/accessKey.ts)
"use client";

import { KeyRound, Check } from "lucide-react";
import { useState, useSyncExternalStore } from "react";
import { accessKey } from "@/lib/accessKey";

export function AccessKeyBox({ onSaved, highlight = false }: { onSaved?: () => void; highlight?: boolean }) {
  const saved = useSyncExternalStore(accessKey.subscribe, accessKey.get, accessKey.getServerSnapshot);
  const [editing, setEditing] = useState(false);
  const [value, setValue] = useState("");

  const save = () => {
    if (!value.trim()) return;
    accessKey.set(value);
    setValue("");
    setEditing(false);
    onSaved?.();
  };

  if (saved && !editing && !highlight) {
    return (
      <div className="flex items-center gap-2 rounded-stage bg-inset px-3 py-2.5 text-[12px]">
        <KeyRound size={13} className="shrink-0 text-safe" />
        <span className="flex-1 text-muted">
          접근 키 <span className="font-mono text-faint">••••{saved.slice(-4)}</span>
        </span>
        <button onClick={() => setEditing(true)} className="text-faint transition-colors hover:text-text">
          변경
        </button>
      </div>
    );
  }

  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        save();
      }}
      className={`rounded-stage p-3 ${highlight ? "bg-brand-soft" : "bg-inset"}`}
    >
      <p className="flex items-center gap-1.5 text-[12px] font-medium">
        <KeyRound size={13} /> 접근 키
      </p>
      <p className="mt-1 text-[11px] text-muted">팀에서 받은 키를 입력하세요</p>
      <div className="mt-2.5 flex gap-1.5">
        <input
          type="password"
          value={value}
          onChange={(e) => setValue(e.target.value)}
          placeholder="접근 키"
          autoComplete="off"
          className="h-8 min-w-0 flex-1 rounded-card bg-white px-2.5 font-mono text-[12px] outline-none ring-1 ring-line placeholder:font-sans placeholder:text-muted focus:ring-brand/40"
        />
        <button
          type="submit"
          disabled={!value.trim()}
          className="flex h-8 w-8 shrink-0 items-center justify-center rounded-card bg-brand text-white disabled:bg-chip disabled:text-faint"
          aria-label="접근 키 저장"
        >
          <Check size={14} />
        </button>
      </div>
      {editing && (
        <button type="button" onClick={() => setEditing(false)} className="mt-2 text-[11px] text-faint hover:text-text">
          취소
        </button>
      )}
    </form>
  );
}
