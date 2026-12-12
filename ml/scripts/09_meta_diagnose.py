# 9단계 — Stage 4 메타 분류기 진단 (분석 전용, 학습·저장할 모델 없음, results.csv 에 기록 안 함)
# 배경: 08_train_meta.py 의 메타 분류기가 딥러닝 단독과 거의 같고 중요도가 dl_human_prob 에 몰림
#       → 2단계 FFT·3단계 ELA·4단계 메타데이터(meta_status_code)가 왜 정보를 못 주는지 숫자로 확인
# 1. 입력: 07_meta_features.py 결과 CSV. 세트 B(메타 학습용)·C(테스트)만 씀 → 세트 D·OpenFake·실환경 테스트셋은 쓰지 않음
# 2. 출력: 콘솔 표 + artifacts/<name>/meta_diagnose.json
#    a. 세트·클래스별 meta_status_code 분포 → 실사·AI 모두 0 이면 분류기가 배울 정보가 없음 (원인 1)
#    b. 피처별 단독 AUC (실사 = 양성, 값이 클수록 실사라고 볼 때) + 방향 무시 AUC(max(AUC, 1−AUC)), 세트×변형별
#       → 0.5 근처면 그 피처 하나로는 실사·AI 를 못 가름 (원인 2: 편향 제거로 압축 차이가 사라졌는지)
#    c. 피처와 dl_human_prob 의 상관 (Pearson·Spearman), 세트별 → 높으면 딥러닝과 같은 정보 (원인 4)
#    d. 딥러닝이 헷갈리는 구간(--low ≤ dl_human_prob ≤ --high) 안에서만 다시 계산한 단독 AUC
#       → 메타 분류기가 도움이 될 수 있는 곳은 이 구간뿐 (바깥은 딥러닝이 이미 확신)
#    e. 같은 구간에서 로지스틱 회귀 비교: dl 단독 vs dl + FFT·ELA (세트 B 로 학습, 세트 C 로 평가, 변형별)
#       → 이 구간에서도 AUC 가 안 오르면 지금 FFT·ELA 스칼라 피처로는 개선 여지가 없음
#       (메타데이터는 e 에서 뺌: a 에서 상수면 의미가 없고, 상수가 아니어도 규칙 가감으로 따로 쓰는 신호라서)
# 3. 원인 3(FFT 스칼라 2개가 주기 피크를 뭉갬)·5(ELA 는 부분 편집용)는 이 스크립트로 직접 확인할 수 없음
#    → b·d 에서 FFT·ELA 가 0.5 근처면 "지금 피처로는 정보 없음" 까지만 말할 수 있음, 2-2 스펙트럼 실험으로 확인
#
# 사용 예 (ml/ 폴더):
#   python scripts/09_meta_diagnose.py --features artifacts/meta/exp013/features.csv --name meta_diag_exp013
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ML_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ML_DIR.parent / "backend"
sys.path.insert(0, str(ML_DIR))
sys.path.insert(0, str(BACKEND_DIR))

from common import LABEL_REAL, SPLIT_META, SPLIT_TEST, resolve  # noqa: E402

try:
    from app.pipeline.stage4_ensemble import FEATURE_ORDER  # noqa: E402
except ImportError as e:
    sys.exit(f"backend 코드를 불러오지 못함: {e}\n→ pip install -r ../backend/requirements.txt")

DL = "dl_human_prob"
META = "meta_status_code"
FORENSIC = [k for k in FEATURE_ORDER if k.startswith(("fft_", "ela_"))]  # 2·3단계 피처 (FFT 2개 + ELA 3개)
ALL = "전체"  # 변형을 합친 줄 이름


# 피처 CSV 읽기 → 세트 B·C 만
def load_rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    missing = [k for k in FEATURE_ORDER if rows and k not in rows[0]]
    if missing:
        sys.exit(f"피처 CSV 에 칸이 없음: {missing} (07_meta_features.py 결과인지 확인)")
    return [r for r in rows if r["split"] in (SPLIT_META, SPLIT_TEST)]


def col(rows: list[dict[str, str]], k: str) -> np.ndarray:
    return np.array([float(r[k]) for r in rows], dtype=np.float64)


def labels(rows: list[dict[str, str]]) -> np.ndarray:
    return np.array([int(r["label"]) == LABEL_REAL for r in rows], dtype=int)


# 단독 AUC (값이 클수록 실사라고 볼 때)
# 1. 한 클래스만 있거나 값이 모두 같으면 계산하지 않음(None) → 표에 "-" / "상수"
def auc_of(y: np.ndarray, x: np.ndarray) -> float | None:
    if len(set(y.tolist())) < 2:
        return None
    if np.allclose(x, x[0]):
        return None
    return float(roc_auc_score(y, x))


def fmt(v: float | None, w: int = 7) -> str:
    return f"{'-':>{w}}" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:>{w}.3f}"


# 세트 → 변형 → 줄 묶음 (변형 합친 "전체" 포함)
def groups(rows: list[dict[str, str]]) -> dict[str, dict[str, list[dict[str, str]]]]:
    out: dict[str, dict[str, list[dict[str, str]]]] = {}
    for s in (SPLIT_META, SPLIT_TEST):
        part = [r for r in rows if r["split"] == s]
        if not part:
            continue
        out[s] = {ALL: part}
        for v in sorted({r.get("variant", "orig") for r in part}):
            out[s][v] = [r for r in part if r.get("variant", "orig") == v]
    return out


# a. 세트·클래스별 meta_status_code 분포
def meta_distribution(rows: list[dict[str, str]]) -> dict:
    print("\n[a] meta_status_code 분포 (세트 · 클래스 → 값별 장수)")
    out = {}
    for s in (SPLIT_META, SPLIT_TEST):
        for lab, name in ((1, "실사"), (0, "AI")):
            part = [r for r in rows if r["split"] == s and (int(r["label"]) == LABEL_REAL) == bool(lab)]
            c = Counter(int(float(r[META])) for r in part)
            dist = {str(k): c.get(k, 0) for k in (-1, 0, 1)}
            out[f"{s}_{name}"] = {"n": len(part), **dist}
            print(f"  {s} {name:<3} {len(part):>6}장   -1: {dist['-1']:>6}   0: {dist['0']:>6}   +1: {dist['1']:>6}")
    constant = all(v["-1"] == 0 and v["1"] == 0 for v in out.values())
    print(f"  → {'실사·AI 모두 0 뿐 (분류기가 배울 정보 없음)' if constant else '0 이 아닌 값이 있음'}")
    return {"by_set_class": out, "all_zero": constant}


# b·d. 피처별 단독 AUC 표 (세트 × 변형)
def single_auc(gs: dict, title: str) -> dict:
    print(f"\n[{title}] 피처별 단독 AUC (실사 = 양성, 클수록 실사) / 괄호 = 방향 무시 AUC")
    out: dict = {}
    for s, by_v in gs.items():
        for v, part in by_v.items():
            y = labels(part)
            n_real, n_ai = int(y.sum()), int(len(y) - y.sum())
            key = f"{s}/{v}"
            out[key] = {"n_real": n_real, "n_ai": n_ai, "auc": {}}
            cells = []
            for k in FEATURE_ORDER:
                a = auc_of(y, col(part, k))
                out[key]["auc"][k] = None if a is None else {"auc": round(a, 4), "auc_any_dir": round(max(a, 1 - a), 4)}
                cells.append(f"{k}={'상수/-' if a is None else f'{a:.3f}({max(a, 1 - a):.3f})'}")
            print(f"  {key:<16} 실사 {n_real:>5} / AI {n_ai:>5}")
            print("    " + "  ".join(cells))
    return out


# c. 피처와 dl_human_prob 의 상관
def correlation(gs: dict) -> dict:
    print("\n[c] dl_human_prob 와의 상관 (세트 전체, Pearson / Spearman)")
    out: dict = {}
    for s, by_v in gs.items():
        part = by_v[ALL]
        dl = col(part, DL)
        out[s] = {}
        cells = []
        for k in FEATURE_ORDER:
            if k == DL:
                continue
            x = col(part, k)
            if np.allclose(x, x[0]) or np.allclose(dl, dl[0]):
                out[s][k] = None
                cells.append(f"{k}=상수")
                continue
            p = float(pearsonr(dl, x).statistic)
            sp = float(spearmanr(dl, x).statistic)
            out[s][k] = {"pearson": round(p, 4), "spearman": round(sp, 4)}
            cells.append(f"{k}={p:+.2f}/{sp:+.2f}")
        print(f"  {s}: " + "  ".join(cells))
    return out


# 헷갈리는 구간만 남기기
def band(rows: list[dict[str, str]], low: float, high: float) -> list[dict[str, str]]:
    return [r for r in rows if low <= float(r[DL]) <= high]


# e. 헷갈리는 구간에서 로지스틱 회귀 비교 (B 로 학습 → C 로 평가)
# 1. dl 단독: dl_human_prob 하나 / dl+FFT·ELA: dl + FFT 2개 + ELA 3개 (표준화 + class_weight=balanced)
# 2. 평가는 세트 C 의 같은 구간, 변형별 + 전체
def logreg_compare(rows: list[dict[str, str]], low: float, high: float) -> dict:
    print(f"\n[e] 헷갈리는 구간 ({low} ≤ dl ≤ {high}) 로지스틱 회귀: 세트 B 학습 → 세트 C 평가")
    train = band([r for r in rows if r["split"] == SPLIT_META], low, high)
    test = band([r for r in rows if r["split"] == SPLIT_TEST], low, high)
    yt = labels(train)
    if len(set(yt.tolist())) < 2:
        print("  세트 B 의 이 구간에 실사·AI 가 모두 있지 않아 비교할 수 없음")
        return {"skipped": "B 구간에 한 클래스뿐", "n_train": len(train)}
    feats = {"dl_only": [DL], "dl_fft_ela": [DL, *FORENSIC]}
    models = {}
    for name, ks in feats.items():
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        m.fit(np.column_stack([col(train, k) for k in ks]), yt)
        models[name] = (m, ks)
    print(f"  학습: 세트 B 구간 {len(train)}장 (실사 {int(yt.sum())} / AI {int(len(yt) - yt.sum())})")
    out = {"n_train": len(train), "n_train_real": int(yt.sum()), "eval": {}}
    variants = [ALL, *sorted({r.get("variant", "orig") for r in test})]
    print(f"  {'세트 C 변형':<12}{'장수':>6}{'dl 단독':>9}{'dl+FFT·ELA':>12}{'차이':>8}")
    for v in variants:
        part = test if v == ALL else [r for r in test if r.get("variant", "orig") == v]
        y = labels(part)
        if len(set(y.tolist())) < 2:
            continue
        res = {}
        for name, (m, ks) in models.items():
            p = m.predict_proba(np.column_stack([col(part, k) for k in ks]))[:, list(m.classes_).index(1)]
            res[name] = float(roc_auc_score(y, p))
        diff = res["dl_fft_ela"] - res["dl_only"]
        out["eval"][v] = {"n": len(part), "n_real": int(y.sum()), **{k: round(x, 4) for k, x in res.items()}, "diff": round(diff, 4)}
        print(f"  {v:<12}{len(part):>6}{res['dl_only']:>9.3f}{res['dl_fft_ela']:>12.3f}{diff:>+8.3f}")
    coef = models["dl_fft_ela"][0][-1].coef_[0]
    out["coef_dl_fft_ela"] = {k: round(float(c), 4) for k, c in zip(feats["dl_fft_ela"], coef)}
    print(f"  dl+FFT·ELA 계수 (표준화 후): {out['coef_dl_fft_ela']}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 4 메타 분류기 진단 (분석 전용)")
    ap.add_argument("--features", required=True, help="07_meta_features.py 결과 CSV")
    ap.add_argument("--name", required=True, help="결과 폴더 이름 (artifacts/<name>/meta_diagnose.json)")
    ap.add_argument("--low", type=float, default=0.3, help="헷갈리는 구간 아래 (dl_human_prob)")
    ap.add_argument("--high", type=float, default=0.8, help="헷갈리는 구간 위 (dl_human_prob)")
    args = ap.parse_args()

    rows = load_rows(resolve(args.features))
    if not rows:
        sys.exit("세트 B·C 줄이 없음")
    gs = groups(rows)
    print(f"입력: {args.features}  (세트 B {sum(r['split'] == SPLIT_META for r in rows)}장, C {sum(r['split'] == SPLIT_TEST for r in rows)}장)")

    report = {
        "features_csv": args.features,
        "band": [args.low, args.high],
        "a_meta_distribution": meta_distribution(rows),
        "b_single_auc": single_auc(gs, "b"),
        "c_corr_with_dl": correlation(gs),
    }
    band_rows = band(rows, args.low, args.high)
    print(f"\n헷갈리는 구간 {args.low}~{args.high}: B {sum(r['split'] == SPLIT_META for r in band_rows)}장, C {sum(r['split'] == SPLIT_TEST for r in band_rows)}장")
    report["d_band_single_auc"] = single_auc(groups(band_rows), "d") if band_rows else {}
    report["e_band_logreg"] = logreg_compare(rows, args.low, args.high)

    out_dir = ML_DIR / "artifacts" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "meta_diagnose.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
