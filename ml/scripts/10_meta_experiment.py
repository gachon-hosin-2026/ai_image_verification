# 10단계 — 메타 분류기 피처 실험 (서비스용 파일은 만들지 않음, 비교·기록만)
# 1. 설정(configs/expNNN_*.yaml)의 feature_groups 로 피처를 골라 세트 B 로 학습 → 세트 C·D 변형별 평가
#    피처 묶음: dl (dl_human_prob) / fft_ela (지금 서버 FFT 2개 + ELA 3개) / ctx (맥락) / spec (스펙트럼)
#    → ctx·spec 은 07b_spectrum_features.py 결과(extra)를 path 로 이어 붙임
# 2. 비교 기준: 같은 평가 묶음에서 지금 서비스 점수(dl_human_prob + Stage 1 규칙 가감, service_score) (0.5 기준, 05_train_head.metrics 와 같은 지표)
#    + 딥러닝이 헷갈리는 구간(0.3~0.8) 안 AUC 도 같이 표시 → 메타가 도움이 될 수 있는 곳
#    + 같은 실사 오탐에서의 AI 놓침: 세트 B 에서 실사 오탐이 TARGET_FPR(5%) 가 되는 기준값을 정해 C·D 에 그대로 적용
#      → 0.5 기준은 모델마다 판정 기울기가 달라 오탐·놓침을 바로 비교할 수 없음 (메타는 오탐↑ 놓침↓ 로 기울어짐)
#      → 메타의 B 점수는 학습에 쓴 줄이라 과하게 확신함 → 5겹 교차 검증 점수(cross_val_predict)로 기준값을 정함
# 3. 세트 D 에는 AI 만 있으므로 같은 변형의 C 실사와 섞어서 평가 (08_train_meta 와 같은 방식)
# 4. 학습은 세트 B 만. 세트 C·D·OpenFake·실환경 테스트셋은 평가만 (학습·기준값 조정에 안 씀)
#    + split S (FODB 진짜 SNS 사본, 실사만) 가 있으면 C 의 AI 흉내 사본(wa·fb)과 섞어 따로 평가
#    → OpenFake·실환경 테스트셋은 --eval 이름=피처CSV,extraCSV 로 붙임 (07·07b 를 그 manifest 로 돌린 결과)
#      기준값은 세트 B 에서 정한 값을 그대로 쓰고 results.csv 에는 남기지 않음 (meta_report.json 에만)
# 5. 결과: artifacts/<name>/meta_report.json + experiments/results.csv (backbone 칸 = "meta_<모델>", exp 칸 = name)
#    → backend 점수 규칙·FEATURE_ORDER·SCORE_MODE 는 건드리지 않음 (좋은 결과가 나오면 채팅으로 제안)
#
# 사용 예 (ml/ 폴더):
#   python scripts/10_meta_experiment.py --config configs/exp014_meta_fftela.yaml
#   서버용 파일까지: ... --config configs/exp024_native_meta_gate_lr.yaml --save
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

ML_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML_DIR))
sys.path.insert(0, str(ML_DIR / "scripts"))
sys.path.insert(0, str(ML_DIR.parent / "backend"))

from common import LABEL_REAL, SPLIT_META, SPLIT_TEST, SPLIT_UNSEEN, load_config, rel, resolve, set_seed  # noqa: E402

try:
    from app.pipeline.stage1_metadata import SCORE_DELTA  # noqa: E402
    from app.pipeline import stage3_model  # noqa: E402
    from app.pipeline.stage4_ensemble import FEATURE_ORDER, XGB_UBJ  # noqa: E402
except ImportError as e:
    sys.exit(f"backend 코드를 불러오지 못함: {e}\n→ pip install -r ../backend/requirements.txt")

train_head = __import__("05_train_head")  # metrics·RESULTS_CSV·RESULT_FIELDS
DL = "dl_human_prob"
BAND = (0.3, 0.8)
TARGET_FPR = 0.05
SNS_SPLIT = "S"
# 진짜 SNS 사본 → 짝지을 AI 흉내 사본 (긴 변: facebook 960·instagram 1080 → fb, 나머지 1280~2048 → wa)
SNS_LIKE = {"real_facebook": "fb", "real_instagram": "fb", "real_whatsapp": "wa", "real_telegram": "wa",
            "real_twitter": "wa"}


# 피처 CSV + extra CSV 를 path 로 이어 붙이기
# 1. extra 가 없는 줄은 뺌 (07b 에서 깨진 파일 등) → 뺀 장수를 출력
def load_rows(cfg: dict) -> list[dict[str, str]]:
    with open(resolve(cfg["features"]), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not cfg.get("extra"):
        return rows
    with open(resolve(cfg["extra"]), newline="", encoding="utf-8") as f:
        extra = {r["path"]: r for r in csv.DictReader(f)}
    merged = [{**r, **extra[r["path"]]} for r in rows if r["path"] in extra]
    if len(merged) < len(rows):
        print(f"extra 피처가 없어 뺀 줄: {len(rows) - len(merged)}")
    return merged


# 피처 묶음 이름 → 칸 이름 목록
def columns(groups: list[str], header: list[str]) -> list[str]:
    table = {
        "dl": [DL],
        "fft_ela": [k for k in FEATURE_ORDER if k.startswith(("fft_", "ela_"))],
        "ctx": [k for k in header if k.startswith("ctx_")],
        "spec": [k for k in header if k.startswith("spec_")],
        "meta": ["meta_status_code"],
    }
    cols: list[str] = []
    for g in groups:
        if g not in table:
            sys.exit(f"모르는 피처 묶음: {g} (dl·fft_ela·ctx·spec)")
        if not table[g]:
            sys.exit(f"피처 묶음 {g} 의 칸이 CSV 에 없음 → extra 설정 확인")
        cols += [k for k in table[g] if k not in cols]
    return cols


def to_xy(rows: list[dict[str, str]], cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[float(r[k]) for k in cols] for r in rows], dtype=np.float32)
    y = np.array([int(r["label"]) for r in rows], dtype=int)
    return x, y


# 분류기 (08_train_meta.build 와 같은 설정, dl 은 "클수록 실사" 단조 제약)
def build(kind: str, cols: list[str], seed: int, params: dict):
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))
    from xgboost import XGBClassifier

    p = {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8,
         "min_child_weight": 5, **params}
    mono = tuple(1 if k == DL else 0 for k in cols)
    return XGBClassifier(**p, monotone_constraints=mono, eval_metric="logloss", random_state=seed, n_jobs=0)


def p_real_of(model, x: np.ndarray) -> np.ndarray:
    return model.predict_proba(x)[:, list(model.classes_).index(LABEL_REAL)]


# 헷갈리는 구간(dl 0.3~0.8) 안 AUC (한 클래스뿐이면 nan)
def band_auc(y: np.ndarray, dl: np.ndarray, p: np.ndarray) -> float:
    m = (dl >= BAND[0]) & (dl <= BAND[1])
    return float(roc_auc_score(y[m], p[m])) if len(set(y[m].tolist())) == 2 else float("nan")


# 세트 B 실사의 TARGET_FPR 분위수 = 기준값 (이보다 낮으면 AI 판정 → B 실사의 5% 가 AI 로 잘못 판정됨)
# 지금 서비스 점수 (SCORE_MODE=dl): 딥러닝 확률 + Stage 1 규칙 가감 (카메라 +5, AI 서명 −15 → 0~1 로 자름)
# 1. 비교 기준을 이것으로 함 → 메타 분류기가 "지금 서비스보다" 나은지 봄 (딥러닝만보다 공정)
# 2. 가감 값은 backend stage1_metadata.SCORE_DELTA 를 그대로 가져옴
def service_score(rows: list[dict[str, str]]) -> np.ndarray:
    dl = np.array([float(r[DL]) for r in rows])
    delta = np.array([SCORE_DELTA[int(float(r["meta_status_code"]))] for r in rows]) / 100.0
    return np.clip(dl + delta, 0.0, 1.0)


# 구간 제한 (설정 gate): dl_human_prob 가 gate 안이면 메타 점수, 밖이면 지금 서비스 점수
# 2. calib (xs, ys) 가 있으면 구간 안 메타 점수를 np.interp(p, xs, ys) 로 바꿈 (아래 calibration 참고)
def gated(p: np.ndarray, rows: list[dict[str, str]], gate: list[float] | None, calib=None) -> np.ndarray:
    if not gate:
        return p
    if calib is not None:
        p = np.interp(p, calib[0], calib[1])
    dl = np.array([float(r[DL]) for r in rows])
    return np.where((dl >= gate[0]) & (dl <= gate[1]), p, service_score(rows))


# 구간 안 점수 보정표 (설정 calibrate: true, 세트 B 만 씀)
# 1. 세트 B 구간 안에서 메타 점수(교차 검증 점수)의 분위수 → 같은 분위수의 지금 서비스 점수 로 옮기는 표 (101점)
#    → 순서는 메타 분류기 것, 점수 크기는 지금 서비스와 같은 분포 → 등급(80/55/30) 비율이 크게 바뀌지 않음
#    → 보정이 없으면 구간 안 사진이 실사 쪽으로 크게 밀려 AI "안전" 이 늘어남 (exp024 서버 점수 확인: OpenFake AI 안전 424→780장)
# 2. 반환 (xs, ys): xs 는 단조 증가로 맞춤 (np.interp 조건)
def calibration(p_band: np.ndarray, service_band: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = np.linspace(0, 1, 101)
    xs = np.maximum.accumulate(np.quantile(p_band, q))
    xs = xs + np.arange(len(xs)) * 1e-9  # 같은 값이 겹치면 아주 조금씩 벌림
    return xs, np.quantile(service_band, q)


def threshold_at_fpr(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.quantile(p[y == LABEL_REAL], TARGET_FPR))


# 기준값 t 에서 (실사 오탐, AI 놓침)
def at_threshold(y: np.ndarray, p: np.ndarray, t: float) -> tuple[float, float]:
    real = y == LABEL_REAL
    return float((p[real] < t).mean()), float((p[~real] >= t).mean())


# 서버용 분류기 파일 (backend stage4_ensemble.load_meta_classifier 형식)
# 1. 피처가 FEATURE_ORDER 와 같아야 함 (서버는 이 7개만 계산) → 다르면 멈춤
# 2. xgb 는 XGBoost 자체 형식 바이트(08_train_meta 와 같음), logreg 는 sklearn 파이프라인 그대로
# 3. gate 가 있으면 같이 넣음 → 서버가 dl_human_prob 가 구간 밖이면 dl 방식으로 계산
#    calibration 이 있으면 {"x", "y"} 로 넣음 → 서버가 구간 안 점수를 np.interp 로 보정
# 4. 이 파일은 backend/models/ 에 복사해서 씀, Git 에는 안 올림
def save_bundle(path: Path, model, kind: str, cols: list[str], info: dict, gate, calib=None, onnx: Path | None = None) -> None:
    if tuple(cols) != tuple(FEATURE_ORDER):
        sys.exit(f"--save 는 피처가 서버 FEATURE_ORDER 와 같을 때만 가능 (지금 {len(cols)}개: {cols})")
    import joblib

    bundle = {"model": model, "features": list(FEATURE_ORDER), "info": info}
    if kind == "xgb":
        bundle.update(model=bytes(model.get_booster().save_raw("ubj")), model_format=XGB_UBJ)
    if gate:
        bundle["gate"] = [float(gate[0]), float(gate[1])]
    if calib is not None:
        bundle["calibration"] = {"x": [float(v) for v in calib[0]], "y": [float(v) for v in calib[1]]}
    # 학습 피처(dl_human_prob)를 만든 딥러닝 모델의 지문 → 서버가 다른 detector.onnx 와 짝지으면 dl 방식으로 돎
    session = stage3_model.load_model(onnx)
    bundle["detector"] = stage3_model.fingerprint(session)
    bundle["info"] = {**info, "detector_file": onnx.name, "detector_size": onnx.stat().st_size}
    joblib.dump(bundle, path)
    print(f"저장: {path} → backend/models/ 에 복사, .env SCORE_MODE=meta")


def main() -> None:
    ap = argparse.ArgumentParser(description="메타 분류기 피처 실험")
    ap.add_argument("--config", required=True)
    ap.add_argument("--no-log", action="store_true", help="results.csv 에 기록하지 않음 (연습용)")
    ap.add_argument("--eval", action="append", default=[], metavar="이름=피처CSV,extraCSV",
                    help="시험 전용 세트 추가 평가 (OpenFake·실환경 테스트셋). 학습·기준값에는 안 씀, results.csv 에도 안 남김")
    ap.add_argument("--onnx", default="../backend/models/detector.onnx",
                    help="--save 때 지문을 남길 딥러닝 모델 (features.csv 의 dl_human_prob 를 만든 것과 같은 파일)")
    ap.add_argument("--save", action="store_true",
                    help="서버용 분류기 파일 저장 (artifacts/<name>/meta_xgb.joblib, 피처가 FEATURE_ORDER 와 같을 때만)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed = cfg.get("seed", 42)
    set_seed(seed)

    rows = load_rows(cfg)
    cols = columns(cfg["feature_groups"], list(rows[0].keys()))
    kind = cfg.get("model", "xgb")
    train = [r for r in rows if r["split"] == SPLIT_META]
    x, y = to_xy(train, cols)
    model = build(kind, cols, seed, cfg.get("xgb", {}))
    if kind == "xgb":
        model.fit(x, y, sample_weight=compute_sample_weight("balanced", y))
    else:
        model.fit(x, y)
    fit_params = {"sample_weight": compute_sample_weight("balanced", y)} if kind == "xgb" else {}
    oof = cross_val_predict(build(kind, cols, seed, cfg.get("xgb", {})), x, y, method="predict_proba",
                            cv=StratifiedKFold(5, shuffle=True, random_state=seed), params=fit_params)
    gate = cfg.get("gate")  # [아래, 위]: 이 구간 밖은 지금 서비스 점수 그대로 (딥러닝이 확신하는 사진은 안 건드림)
    p_oof = oof[:, list(np.unique(y)).index(LABEL_REAL)]
    calib = None
    if gate and cfg.get("calibrate"):
        dl_b = np.array([float(r[DL]) for r in train])
        band_b = (dl_b >= gate[0]) & (dl_b <= gate[1])
        calib = calibration(p_oof[band_b], service_score(train)[band_b])
    t_meta = threshold_at_fpr(y, gated(p_oof, train, gate, calib))
    t_dl = threshold_at_fpr(y, service_score(train))
    print(f"{cfg['name']}: 피처 {len(cols)}개 ({'+'.join(cfg['feature_groups'])}), 모델 {kind}")
    print(f"학습: 세트 B {len(train)}장 (실사 {int((y == LABEL_REAL).sum())} / AI {int((y != LABEL_REAL).sum())})")

    test = [r for r in rows if r["split"] == SPLIT_TEST]
    unseen = [r for r in rows if r["split"] == SPLIT_UNSEEN]
    variants = sorted({r["variant"] for r in test + unseen})
    print(f"실사 오탐 {TARGET_FPR:.0%} 기준값 (세트 B): 서비스(dl+규칙) {t_dl:.3f} / 메타 {t_meta:.3f}")
    report, log_rows = [], []
    print(f"\n{'세트':<4}{'변형':<11}{'장수':>6} │ {'AUC 서비스→메타':>14}{'구간 AUC':>16}"
          f"{'0.5 오탐':>15}{'0.5 놓침':>15} │ {'B5% 오탐':>15}{'B5% 놓침':>15}")
    pools = [(SPLIT_TEST, test, variants), (SPLIT_UNSEEN, unseen, variants)]
    # 진짜 SNS 사본 (11_build_native --real-sns, split S, 실사만) → 비슷한 크기의 C AI 메신저 흉내 사본과 섞어 평가
    sns = [r for r in rows if r["split"] == SNS_SPLIT]
    if sns:
        pools.append((SNS_SPLIT, sns, sorted({r["variant"] for r in sns})))
    for spec in args.eval:
        name, _, paths = spec.partition("=")
        feat, _, extra = paths.partition(",")
        ext = load_rows({"features": feat, "extra": extra or None})
        pools.append((name, ext, sorted({r["variant"] for r in ext})))
    for eval_set, pool, vs in pools:
        for v in [*vs, "전체"]:
            part = [r for r in pool if v == "전체" or r["variant"] == v]
            if eval_set == SNS_SPLIT:
                like = {SNS_LIKE.get(v, "wa")} if v != "전체" else set(SNS_LIKE.values())
                part = part + [r for r in test if r["variant"] in like and int(r["label"]) != LABEL_REAL]
            if eval_set == SPLIT_UNSEEN:
                part = part + [r for r in test if (v == "전체" or r["variant"] == v) and int(r["label"]) == LABEL_REAL]
            if not part:
                continue
            xe, ye = to_xy(part, cols)
            if len(set(ye.tolist())) < 2:
                continue
            dl = np.array([float(r[DL]) for r in part])
            sv = service_score(part)
            pm = gated(p_real_of(model, xe), part, gate, calib)
            m_meta, m_dl = train_head.metrics(ye, pm), train_head.metrics(ye, sv)
            b_meta, b_dl = band_auc(ye, dl, pm), band_auc(ye, dl, sv)
            f_dl, k_dl = at_threshold(ye, sv, t_dl)
            f_meta, k_meta = at_threshold(ye, pm, t_meta)
            print(f"{eval_set:<4}{v:<11}{len(ye):>6} │ {m_dl['auc']:>6.3f}→{m_meta['auc']:.3f}{b_dl:>9.3f}→{b_meta:.3f}"
                  f"{m_dl['real_fpr']:>9.3f}→{m_meta['real_fpr']:.3f}{m_dl['ai_miss']:>9.3f}→{m_meta['ai_miss']:.3f} │"
                  f"{f_dl:>9.3f}→{f_meta:.3f}{k_dl:>9.3f}→{k_meta:.3f}")
            n_real = int((ye == LABEL_REAL).sum())
            report.append({"set": eval_set, "variant": v, "n_real": n_real, "n_ai": len(ye) - n_real,
                           "meta": m_meta, "service": m_dl, "dl_only": train_head.metrics(ye, dl), "band_auc_meta": b_meta, "band_auc_dl": b_dl,
                           "at_b_fpr5": {"meta": {"real_fpr": f_meta, "ai_miss": k_meta},
                                         "service": {"real_fpr": f_dl, "ai_miss": k_dl}}})
            if v != "전체" and eval_set in (SPLIT_TEST, SPLIT_UNSEEN):
                log_rows.append({
                    "time": datetime.now().isoformat(timespec="seconds"), "exp": cfg["name"],
                    "backbone": f"meta_{kind}", "input_mode": "stage4", "train_variants": "B",
                    "eval_set": eval_set, "variant": v, "n_real": n_real, "n_ai": len(ye) - n_real,
                    **{k: round(float(val), 4) for k, val in m_meta.items()},
                })

    if kind == "xgb":
        imp = dict(zip(cols, map(float, model.feature_importances_)))
    else:
        imp = dict(zip(cols, map(float, np.abs(model[-1].coef_[0]))))
    by_group = {g: round(sum(imp[k] for k in columns([g], cols)), 3) for g in cfg["feature_groups"]}
    print(f"\n묶음별 중요도{'(xgb gain 비율)' if kind == 'xgb' else '(|계수| 합)'}: {by_group}")

    out_dir = ML_DIR / "artifacts" / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {"name": cfg["name"], "config": rel(resolve(args.config)), "model": kind, "features": cols,
            "n_train": len(train), "seed": seed, "created": datetime.now().isoformat(timespec="seconds"),
            "importance_by_group": by_group,
            "threshold_b_fpr5": {"meta": t_meta, "service": t_dl}}
    (out_dir / "meta_report.json").write_text(json.dumps({"info": info, "eval": report}, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    print(f"저장: {out_dir / 'meta_report.json'}")
    if args.save:
        save_bundle(out_dir / "meta_xgb.joblib", model, kind, cols, info, gate, calib, resolve(args.onnx))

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
