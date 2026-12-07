# 8단계 — 메타 분류기(Stage 4) 학습 + 평가 + 저장
# 1. 07 이 만든 피처 CSV 에서 세트 B 로 학습, 세트 C(테스트)·D(처음 보는 생성기) 를 변형별로 평가
#    D 에는 AI 만 있으므로 같은 변형의 C 실사와 섞어서 평가 (05_train_head 와 같은 방식)
# 2. 비교 기준: 딥러닝 확률(dl_human_prob) 하나만 쓴 점수 → 메타 분류기가 이것보다 나아야 쓸 의미가 있음
# 3. 저장: artifacts/<name>/meta_xgb.joblib = {"model", "features", "info"} → backend/models/ 에 복사
#    backend stage4_ensemble.load_meta_classifier 가 features 순서를 FEATURE_ORDER 와 비교함
#    xgb 는 model 칸에 XGBoost 자체 형식 바이트 + "model_format": "xgboost-ubj"
#    → XGBoost 객체를 pickle 로 넣으면 다른 OS(Linux 학습 → Windows 서버)에서 못 읽음
# 4. 결과를 experiments/results.csv 에 기록 (backbone 칸 = "meta_<모델>", exp 칸 = --name)
#
# 사용 예 (ml/ 폴더):
#   python scripts/08_train_meta.py --features artifacts/meta/exp013/features.csv --name meta_exp013
#   python scripts/08_train_meta.py --features ... --name meta_exp013_lr --model logreg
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

ML_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML_DIR))
sys.path.insert(0, str(ML_DIR / "scripts"))
sys.path.insert(0, str(ML_DIR.parent / "backend"))

from common import LABEL_REAL, SPLIT_META, SPLIT_TEST, SPLIT_UNSEEN, rel, resolve, set_seed  # noqa: E402

try:
    from app.pipeline.stage4_ensemble import FEATURE_ORDER, XGB_UBJ  # noqa: E402
except ImportError as e:
    sys.exit(f"backend 코드를 불러오지 못함: {e}\n→ pip install -r ../backend/requirements.txt")

train_head = __import__("05_train_head")  # metrics·RESULTS_CSV·RESULT_FIELDS 를 05 와 똑같이 씀


# 피처 CSV 읽기
def load_rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# 피처 줄 → (피처 배열, 라벨 배열)
def to_xy(rows: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[float(r[k]) for k in FEATURE_ORDER] for r in rows], dtype=np.float32)
    y = np.array([int(r["label"]) for r in rows], dtype=int)
    return x, y


# 분류기 만들기
# 1. xgb: 얕은 나무 (피처 7개·수천 장이라 깊으면 과적합). dl_human_prob 는 "클수록 실사" 단조 제약
#    → 딥러닝이 실사라고 볼수록 점수가 내려가는 이상한 규칙을 배우지 못하게 함
# 2. logreg: 비교용 (표준화 + 로지스틱 회귀)
def build(kind: str, seed: int):
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    from xgboost import XGBClassifier

    mono = tuple(1 if k == "dl_human_prob" else 0 for k in FEATURE_ORDER)
    return XGBClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        min_child_weight=5, monotone_constraints=mono, eval_metric="logloss", random_state=seed, n_jobs=0,
    )


# 실사 확률 (classes_ 순서에서 실사 열을 찾아서 꺼냄)
def p_real_of(model, x: np.ndarray) -> np.ndarray:
    classes = list(model.classes_)
    return model.predict_proba(x)[:, classes.index(LABEL_REAL)]


# 메타 분류기 학습 → 평가 → 서버용 파일 저장
def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 4 메타 분류기 학습·평가")
    ap.add_argument("--features", required=True, help="07_meta_features.py 결과 CSV")
    ap.add_argument("--name", required=True, help="실험 이름 (artifacts/<name>/, results.csv 의 exp 칸)")
    ap.add_argument("--model", choices=["xgb", "logreg"], default="xgb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-log", action="store_true", help="results.csv 에 기록하지 않음 (연습용)")
    args = ap.parse_args()
    set_seed(args.seed)

    rows = load_rows(resolve(args.features))
    train = [r for r in rows if r["split"] == SPLIT_META]
    if not train or len({r["label"] for r in train}) < 2:
        sys.exit("세트 B 에 실사·AI 가 모두 있어야 학습할 수 있음")

    x, y = to_xy(train)
    model = build(args.model, args.seed)
    weight = compute_sample_weight("balanced", y)
    if args.model == "xgb":
        model.fit(x, y, sample_weight=weight)
    else:
        model.fit(x, y)
    print(f"학습: 세트 B {len(train)}장 (실사 {int((y == LABEL_REAL).sum())} / AI {int((y != LABEL_REAL).sum())})")

    # 평가: 세트 C 변형별 + 세트 D(AI) + 같은 변형의 C 실사
    test = [r for r in rows if r["split"] == SPLIT_TEST]
    unseen = [r for r in rows if r["split"] == SPLIT_UNSEEN]
    variants = sorted({r["variant"] for r in test + unseen})
    log_rows, report = [], []
    print(f"\n{'세트':<4}{'변형':<12}{'장수':>6}  {'':10}{'AUC':>7}{'정확도':>8}{'실사 오탐':>9}{'AI 놓침':>8}")
    for eval_set, pool in ((SPLIT_TEST, test), (SPLIT_UNSEEN, unseen)):
        for v in variants:
            part = [r for r in pool if r["variant"] == v]
            if eval_set == SPLIT_UNSEEN:
                part = part + [r for r in test if r["variant"] == v and int(r["label"]) == LABEL_REAL]
            xe, ye = to_xy(part) if part else (None, None)
            if xe is None or len(set(ye)) < 2:
                continue
            m_meta = train_head.metrics(ye, p_real_of(model, xe))
            m_dl = train_head.metrics(ye, xe[:, FEATURE_ORDER.index("dl_human_prob")])
            for tag, m in (("딥러닝만", m_dl), ("메타", m_meta)):
                print(f"{eval_set:<4}{v:<12}{len(ye):>6}  {tag:<10}{m['auc']:>7.3f}{m['acc']:>8.3f}"
                      f"{m['real_fpr']:>9.3f}{m['ai_miss']:>8.3f}")
            n_real = int((ye == LABEL_REAL).sum())
            report.append({"set": eval_set, "variant": v, "meta": m_meta, "dl_only": m_dl})
            log_rows.append({
                "time": datetime.now().isoformat(timespec="seconds"), "exp": args.name,
                "backbone": f"meta_{args.model}", "input_mode": "stage4", "train_variants": "B",
                "eval_set": eval_set, "variant": v, "n_real": n_real, "n_ai": len(ye) - n_real,
                **{k: round(float(val), 4) for k, val in m_meta.items()},
            })

    # 피처 중요도 (xgb) 또는 계수 (logreg) → 어떤 수치에 기대는지 확인
    if args.model == "xgb":
        imp = {k: round(float(v), 3) for k, v in zip(FEATURE_ORDER, model.feature_importances_)}
    else:
        imp = {k: round(float(v), 3) for k, v in zip(FEATURE_ORDER, model[-1].coef_[0])}
    print(f"\n피처 중요도/계수: {imp}")

    out_dir = ML_DIR / "artifacts" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {
        "name": args.name, "model": args.model, "features_csv": rel(resolve(args.features)),
        "n_train": len(train), "seed": args.seed, "created": datetime.now().isoformat(timespec="seconds"),
        "importance": imp,
    }
    bundle = {"model": model, "features": list(FEATURE_ORDER), "info": info}
    if args.model == "xgb":
        bundle.update(model=bytes(model.get_booster().save_raw("ubj")), model_format=XGB_UBJ)
    joblib.dump(bundle, out_dir / "meta_xgb.joblib")
    (out_dir / "meta_report.json").write_text(json.dumps({"info": info, "eval": report}, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    print(f"저장: {out_dir / 'meta_xgb.joblib'} → backend/models/ 에 복사")

    if not args.no_log and log_rows:
        new = not train_head.RESULTS_CSV.exists()
        with open(train_head.RESULTS_CSV, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=train_head.RESULT_FIELDS)
            if new:
                w.writeheader()
            w.writerows(log_rows)
        print(f"기록: {train_head.RESULTS_CSV} ({len(log_rows)}줄)")


if __name__ == "__main__":
    main()
