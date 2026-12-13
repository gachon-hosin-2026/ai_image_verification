# 설문 결과 집계 — 점수 방식(dl / meta)별로 사용자가 알려 준 정답과 등급이 얼마나 맞는지 봄
# 1. 대상: 실제 모드(production) 분석 중 설문에서 "실제로는 어떤 이미지인가요" 를 실사(REAL) 또는 AI 로 답한 것
#    → 재압축 테스트 결과(source_type=recompress)와 Mock 결과는 뺌. 같은 분석에 설문이 여러 번이면 마지막 답만
# 2. 묶음
#    - 점수 방식: 저장 때의 result_json._pipeline.score (없으면 dl)
#    - 분류기 점수: 내역서 FFT 줄이 "(메타 분류기 보정)" 으로 끝나면 분류기가 점수를 낸 사진 (딥러닝 확률 0.3~0.8)
# 3. 보는 값
#    - 실사 오판: 실사인데 경고·위험 등급 비율 / AI 놓침: AI 인데 안전 등급 비율
#    - 등급 4칸 개수 (안전 / 주의 / 경고 / 위험)
# 4. 파일 이름·주소·설문 메모는 출력하지 않음 (숫자만) → 결과를 채팅·이슈에 그대로 붙여도 됨
#
# 사용 예 (backend/ 폴더, 서버와 같은 .env 의 DATABASE_URL 을 씀):
#   .venv\Scripts\python -m scripts.feedback_report
#   .venv\Scripts\python -m scripts.feedback_report --since 2026-12-14     # 이 날짜(UTC) 이후 분석만
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone

from app.db.database import SessionLocal
from app.db.models import Analysis, Feedback, as_utc

GRADES = ("SAFE_LIKELY_REAL", "CAUTION_EDITED_OR_RECOMPRESSED", "WARNING_AI_SUSPECTED", "DANGER_HIGHLY_LIKELY_AI")
SHORT = {"SAFE_LIKELY_REAL": "안전", "CAUTION_EDITED_OR_RECOMPRESSED": "주의",
         "WARNING_AI_SUSPECTED": "경고", "DANGER_HIGHLY_LIKELY_AI": "위험"}
LABELS = ("REAL", "AI")
CLASSIFIER_TAIL = "(메타 분류기 보정)"  # backend stage5_report.NOTE_CLASSIFIER


# 분석 1건의 묶음 이름: "dl" / "meta·분류기" / "meta·dl 그대로"
def group_of(result_json: dict) -> str:
    mode = (result_json.get("_pipeline") or {}).get("score", "dl")
    if mode != "meta":
        return "dl"
    breakdown = result_json.get("breakdown") or []
    used = len(breakdown) > 1 and str(breakdown[1].get("detail", "")).endswith(CLASSIFIER_TAIL)
    return "meta·분류기" if used else "meta·dl 그대로"


# 설문 답이 있는 실제 모드 분석 → (묶음, 정답, 등급) 목록
def load_rows(since: datetime | None) -> list[tuple[str, str, str]]:
    with SessionLocal() as db:
        q = (db.query(Feedback, Analysis).join(Analysis, Feedback.analysis_id == Analysis.id)
             .filter(Analysis.mode == "production", Analysis.source_type != "recompress")
             .order_by(Feedback.created_at))
        last: dict[str, tuple[str, str, str]] = {}
        for fb, an in q:
            if since is not None and as_utc(an.created_at) < since:
                continue
            if fb.user_label not in LABELS:
                continue
            last[an.id] = (group_of(an.result_json or {}), fb.user_label, an.grade)
    return list(last.values())


def main() -> None:
    ap = argparse.ArgumentParser(description="설문 결과를 점수 방식별로 집계")
    ap.add_argument("--since", help="이 날짜(UTC, YYYY-MM-DD) 이후 분석만")
    args = ap.parse_args()
    since = datetime.fromisoformat(args.since).replace(tzinfo=timezone.utc) if args.since else None

    rows = load_rows(since)
    print(f"설문 답 있는 실제 모드 분석: {len(rows)}건" + (f" ({args.since} 이후)" if since else ""))
    if not rows:
        return
    table: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for group, label, grade in rows:
        table[(group, label)][grade] += 1
    print(f"\n{'묶음':<14}{'정답':<6}{'건수':>5}  {'안전/주의/경고/위험':<20}{'오판 비율':>10}")
    for (group, label), c in sorted(table.items()):
        n = sum(c.values())
        counts = " / ".join(str(c[g]) for g in GRADES)
        if label == "REAL":
            bad, what = c["WARNING_AI_SUSPECTED"] + c["DANGER_HIGHLY_LIKELY_AI"], "실사→경고·위험"
        else:
            bad, what = c["SAFE_LIKELY_REAL"], "AI→안전"
        print(f"{group:<14}{label:<6}{n:>5}  {counts:<20}{bad / n:>8.1%}  ({what} {bad}건)")


if __name__ == "__main__":
    main()
