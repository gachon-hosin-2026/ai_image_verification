# 5단계 — 헤드 학습 + 평가 + 결과 기록
# 1. 세트 A 의 피처로 로지스틱 회귀 헤드를 학습 (백본은 그대로, 몇 초~몇 분)
# 2. 세트 C(테스트)·D(학습 안 한 생성기)를 변형(원본/카톡/캡처...)별로 평가
#    D 에는 AI 이미지만 있으므로, 같은 변형의 세트 C 실사와 섞어서 평가함
# 3. 설정에 eval_manifest 가 있으면 학습은 manifest, 평가는 eval_manifest 로 함
#    (예: 압축 편향 데이터로 학습한 모델을 편향 없앤 데이터로 평가 → 모델이 압축 흔적에 기댔는지 확인)
# 4. 결과를 experiments/results.csv 에 한 줄씩 추가 → 이 파일을 커밋하면 실험 기록이 남음
#
# 지표 (기준값 0.5, p_real = 실사 확률)
# - acc: 정확도 / auc: 기준값과 무관한 판별력 / f1_ai: AI 를 잡아내는 F1
# - real_fpr: 실사를 AI 로 잘못 판정한 비율 (진짜 사진을 가짜로 몰아가는 가장 해로운 오류)
# - ai_miss: AI 를 실사로 놓친 비율
#
# 사용 예:
#   python scripts/05_train_head.py --config configs/exp000_baseline.yaml
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (  # noqa: E402
    LABEL_AI, LABEL_REAL, ML_DIR, SPLIT_TEST, SPLIT_TRAIN, SPLIT_UNSEEN,
    artifacts_dir, feature_cache_path, load_config, load_feature_cache, read_manifest, rel, resolve, set_seed,
)

RESULTS_CSV = ML_DIR / "experiments" / "results.csv"
RESULT_FIELDS = [
    "time", "exp", "backbone", "input_mode", "train_variants", "eval_set", "variant",
    "n_real", "n_ai", "acc", "auc", "f1_ai", "real_fpr", "ai_miss",
]


# 정확도·실사/AI 별 정답률·AUC 계산 (실사 확률 0.5 기준)
def metrics(y: np.ndarray, p_real: np.ndarray) -> dict[str, float]:
    pred = (p_real >= 0.5).astype(int)
    real, ai = y == LABEL_REAL, y == LABEL_AI
    return {
        "acc": accuracy_score(y, pred),
        "auc": roc_auc_score(y, p_real) if real.any() and ai.any() else float("nan"),
        "f1_ai": f1_score(y, pred, pos_label=LABEL_AI, zero_division=0),
        "real_fpr": float((pred[real] == LABEL_AI).mean()) if real.any() else float("nan"),
        "ai_miss": float((pred[ai] == LABEL_REAL).mean()) if ai.any() else float("nan"),
    }


# 저장된 특징으로 판단층 학습 → 변형별 평가 → 결과 저장
def main() -> None:
    ap = argparse.ArgumentParser(description="헤드 학습 + 평가")
    ap.add_argument("--config", required=True)
    ap.add_argument("--no-log", action="store_true", help="results.csv 에 기록하지 않음 (연습용)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = cfg.get("seed", 42)
    set_seed(seed)

    rows = read_manifest(resolve(cfg["manifest"]))
    eval_rows = read_manifest(resolve(cfg["eval_manifest"])) if cfg.get("eval_manifest") else rows
    cache = load_feature_cache(feature_cache_path(cfg))
    missing = [r["path"] for r in rows + eval_rows if r["path"] not in cache]
    if missing:
        sys.exit(f"피처가 없는 이미지가 {len(missing)}장 있습니다. 04_extract_features.py 를 먼저 실행하세요.")

    def select(split: str, variants: list[str] | None = None, label: int | None = None, src=None):
        sel = [r for r in (rows if src is None else src) if r["split"] == split
               and (variants is None or r["variant"] in variants)
               and (label is None or int(r["label"]) == label)]
        X = np.stack([cache[r["path"]] for r in sel]) if sel else np.empty((0, 0))
        y = np.array([int(r["label"]) for r in sel])
        return X, y

    # ── 학습 ──
    train_variants = cfg.get("train_variants", ["orig"])
    X_tr, y_tr = select(SPLIT_TRAIN, train_variants)
    if len(set(y_tr)) < 2:
        sys.exit("세트 A 에 실사와 AI 가 모두 있어야 학습할 수 있습니다.")
    head_cfg = cfg.get("head", {})
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=head_cfg.get("C", 1.0), max_iter=head_cfg.get("max_iter", 2000),
                           class_weight="balanced", random_state=seed),
    )
    # head.orig_weight: 원본(orig) 사진에 주는 가중치 (기본 1 = 변형과 같게). 변형이 학습의 5/6 이라 원본 성능이 묻히는 것을 막음
    ow = float(head_cfg.get("orig_weight", 1.0))
    sw = None
    if ow != 1.0:
        sw = np.array([ow if r["variant"] == "orig" else 1.0 for r in rows
                       if r["split"] == SPLIT_TRAIN and r["variant"] in train_variants])
    clf.fit(X_tr, y_tr, logisticregression__sample_weight=sw)
    real_col = list(clf.classes_).index(LABEL_REAL)
    print(f"학습: 세트 A {len(y_tr)}장 (실사 {(y_tr == LABEL_REAL).sum()}, AI {(y_tr == LABEL_AI).sum()}) · 변형 {train_variants}"
          f" · C {head_cfg.get('C', 1.0)} · 원본 가중치 {ow}")

    # ── 평가 ──
    all_variants = sorted({r["variant"] for r in eval_rows}, key=lambda v: (v != "orig", v))
    eval_variants = cfg.get("eval_variants") or all_variants
    results = []
    for v in eval_variants:
        # 세트 C: 같은 출처의 테스트
        X, y = select(SPLIT_TEST, [v], src=eval_rows)
        if len(y):
            results.append(("C", v, y, clf.predict_proba(X)[:, real_col]))
        # 세트 D: 학습 안 한 생성기 AI + 세트 C 실사
        X_ai, y_ai = select(SPLIT_UNSEEN, [v], LABEL_AI, src=eval_rows)
        X_re, y_re = select(SPLIT_TEST, [v], LABEL_REAL, src=eval_rows)
        if len(y_ai) and len(y_re):
            X = np.concatenate([X_ai, X_re]); y = np.concatenate([y_ai, y_re])
            results.append(("D", v, y, clf.predict_proba(X)[:, real_col]))

    print(f"\n{'세트':<4}{'변형':<12}{'실사':>6}{'AI':>6}{'acc':>8}{'auc':>8}{'f1_ai':>8}{'실사오탐':>9}{'AI놓침':>8}")
    log_rows, now = [], datetime.now().isoformat(timespec="seconds")
    for es, v, y, p in results:
        m = metrics(y, p)
        print(f"{es:<4}{v:<12}{(y == LABEL_REAL).sum():>6}{(y == LABEL_AI).sum():>6}"
              f"{m['acc']:>8.3f}{m['auc']:>8.3f}{m['f1_ai']:>8.3f}{m['real_fpr']:>9.3f}{m['ai_miss']:>8.3f}")
        log_rows.append({
            "time": now, "exp": cfg["name"], "backbone": cfg["backbone"],
            "input_mode": cfg.get("input_mode", "resize"), "train_variants": "+".join(train_variants),
            "eval_set": es, "variant": v, "n_real": int((y == LABEL_REAL).sum()), "n_ai": int((y == LABEL_AI).sum()),
            **{k: round(val, 4) for k, val in m.items()},
        })

    # ── 저장 ──
    out = artifacts_dir(cfg)
    joblib.dump({"pipeline": clf, "real_col": real_col, "config": cfg}, out / "head.joblib")
    (out / "metrics.json").write_text(json.dumps(log_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n헤드 저장: {rel(out / 'head.joblib')}")

    if not args.no_log:
        new = not RESULTS_CSV.exists() or RESULTS_CSV.stat().st_size == 0
        RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
        with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
            if new:
                w.writeheader()
            w.writerows(log_rows)
        print(f"결과 기록: {rel(RESULTS_CSV)} (+{len(log_rows)}줄) → 커밋하세요")

    if any(r["acc"] > 0.95 for r in log_rows if r["variant"] == "orig"):
        print("⚠️ 정확도가 95% 를 넘습니다. 누수·지름길 학습(파일 형식, 크기 차이)을 먼저 의심하세요.")


if __name__ == "__main__":
    main()
