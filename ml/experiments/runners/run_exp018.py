# exp018 — MLP 판단층 + 기준값 조정 (목표: 최신 생성기 정확도 ↑) · 내 컴퓨터 GPU 버전
# 바꾼 것: 판단층 하나 (014b 의 로지스틱 회귀 → 작은 신경망 MLP). 백본(CLIP ViT-L/14 중간층)·데이터·전처리는 exp014b 와 같음
# 공정하게 고르기 (시험 세트를 보고 고르지 않음)
#   1. 고르기 단계: OpenFake 학습 생성기 8종(HOLDOUT)을 일부러 빼고 학습 → 그 8종을 "처음 보는 생성기" 검증으로 씀
#      (시험 생성기와 같은 계열 Flux·GPT·Nano Banana·Seedream·Ideogram·Recraft·Midjourney 는 빼지 않음)
#      검증 = 기존 B · OpenFake B · 빼 둔 8종(+ OpenFake B 실사), 원본·카톡 → 6개 정확도 평균 = "검증 점수"
#      후보 = 로지스틱 회귀(비교용) + MLP 4가지 설정, 각각 단독 / 011 과 앙상블 → 기준값(0.30~0.70)까지 검증으로 고름
#   2. 고른 설정으로 생성기 전체를 넣어 다시 학습 (최종 모델)
#   3. 시험은 마지막에 한 번: 기존 C·D, OpenFake val C, ai_test, 갤럭시, OpenFake test core·Reddit → exp015 와 비교
#   4. 서버용 ONNX (기준값을 파일 안에 넣음 → backend 그대로) + check_onnx
# 실행: python run_exp018.py   (중간부터: --from 2 = 최종 학습부터) · 결과: _results/exp018/summary.txt
# 다른 실험에서 재사용: python run_exp018.py --tag exp019 --only "MLP h1024 d0.3 wd1e-3"
#   → 결과 _results/exp019, 판단층 artifacts/exp019_mlp, 서버 파일 artifacts/exp019_final (이전 exp018 과도 비교)
# 준비물: exp014 특징 캐시(중간층), exp011 판단층, _results/exp015/feats_*.npz, ml/mlp_head.py, 06b_export_fusion.py (MLP 지원본)
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ML = ROOT / "ml"
REPO_ML = Path(r"C:\Dev\ai_image_verification\ml")
OUT = ROOT / "_results" / "exp018"  # --tag 로 바뀜
FEATS = ROOT / "_results" / "exp015"
CFG_MID = "configs/exp014_openfake_mid.yaml"
HOLDOUT = ["hidream-i1-full", "qwen-image", "kolors-v1.0", "chroma", "mystic", "imagen-4.0", "grok-2-image-1212", "sd-3.5"]
GRID = {  # 이름: (종류, 설정)
    "LR": ("lr", {"C": 0.01}),
    "MLP h1024 d0.3 wd1e-3": ("mlp", {"hidden": 1024, "dropout": 0.3, "weight_decay": 1e-3}),
    "MLP h1024 d0.5 wd1e-2": ("mlp", {"hidden": 1024, "dropout": 0.5, "weight_decay": 1e-2}),
    "MLP h512 d0.3 wd1e-3": ("mlp", {"hidden": 512, "dropout": 0.3, "weight_decay": 1e-3}),
    "MLP h2048 d0.5 wd1e-3": ("mlp", {"hidden": 2048, "dropout": 0.5, "weight_decay": 1e-3}),
}
MLP_COMMON = {"lr": 1e-3, "epochs": 10, "batch": 1024}
EXTRA = {"corebench", "qwenbench"}  # exp020: 최신 상용 생성기 추가 데이터 (AI 만, 세트 A·B·C 는 프롬프트로 나눔)
# exp021: OpenFake test·reddit 도 학습 (팀 시험 목록은 절반만 학습, 나머지 절반이 시험) → 00_add_openfake_more.py
NEWSRC = {"openfake_test", "openfake_reddit"}
# exp020 에서 학습에 들어간, OpenFake test 와 같은 생성기 → test 결과를 "겹치는 / 안 겹치는" 으로 나눠 보고
OVERLAP = {"gpt-image-2", "gpt-image-1.5", "nano-banana-pro", "seedream-v5.0", "flux.2-klein-9b", "z-image-turbo"}
ORIG_W = 2.0
TH_GRID = [round(0.30 + 0.02 * i, 2) for i in range(21)]
os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"


def log(m: str) -> None:
    print(m, flush=True)


def run(args: list[str], tee: Path) -> None:
    log(f"  $ python {' '.join(args)}")
    with open(tee, "w", encoding="utf-8") as f:
        p = subprocess.Popen([sys.executable, *args], cwd=ML, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
        if p.wait() != 0:
            sys.exit(f"실패: {' '.join(args[:3])} (화면을 캡처해서 보내 주세요)")


def main() -> None:
    if not sys.flags.utf8_mode:
        sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=1)
    ap.add_argument("--tag", default="exp018", help="실험 이름 (결과·판단층·서버 파일 이름)")
    ap.add_argument("--only", default="", help="고르기 후보를 이 설정들로만 (쉼표로, 예: 'LR,MLP h1024 d0.3 wd1e-3')")
    a = ap.parse_args()
    global OUT
    OUT = ROOT / "_results" / a.tag
    OUT.mkdir(parents=True, exist_ok=True)
    grid = {k: v for k, v in GRID.items() if not a.only or k in [x.strip() for x in a.only.split(",")]}
    if not grid:
        sys.exit(f"--only 는 {', '.join(GRID)} 중에서")
    os.chdir(ML)
    sys.path.insert(0, str(ML))
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    import mlp_head
    from common import LABEL_AI, LABEL_REAL, feature_cache_path, load_config, load_feature_cache, read_manifest, resolve

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    for need in ("mlp_head.py", "scripts/06b_export_fusion.py", "artifacts/exp011_jpeghist/head.joblib"):
        if not (ML / need).exists():
            sys.exit(f"{need} 가 없어요 (채팅에 알려 주세요)")
    if "mlp_head" not in (ML / "scripts/06b_export_fusion.py").read_text(encoding="utf-8"):
        sys.exit("06b_export_fusion.py 가 MLP 지원본이 아니에요 (채팅에 알려 주세요)")

    log("\n── 0. 특징 불러오기 (CLIP ViT-L/14 중간층 캐시, 1~3분)")
    cache = load_feature_cache(feature_cache_path(load_config(CFG_MID)))
    man = [r for r in read_manifest(resolve(load_config(CFG_MID)["manifest"])) if r["path"] in cache]
    of = lambda r: r["source"] == "openfake"
    ex = lambda r: r["source"] in EXTRA or r["source"] in NEWSRC
    real = lambda r: int(r["label"]) == LABEL_REAL
    TRAIN_V = {"orig", "kakao", "jpeg60", "rejpeg3", "capture", "upscale2x"}

    def stack(rows, dtype=np.float32):
        X = np.empty((len(rows), len(cache[rows[0]["path"]])), dtype=dtype)
        for i, r in enumerate(rows):
            X[i] = cache[r["path"]]
        return X, np.array([int(r["label"]) for r in rows])

    h011 = joblib.load(ML / "artifacts/exp011_jpeghist/head.joblib")["pipeline"]
    c011 = list(h011.classes_).index(LABEL_REAL)
    p011 = lambda X: h011.predict_proba(X[:, -h011.n_features_in_:].astype(np.float32))[:, c011]

    def fit(kind, params, rows):
        X, y = stack(rows, np.float16 if kind == "mlp" else np.float32)
        orig = np.array([r["variant"] == "orig" for r in rows])
        log(f"    학습 {len(y)}장 (실사 {(y == LABEL_REAL).sum()}, AI {(y == LABEL_AI).sum()})")
        if kind == "lr":
            sw = np.where(orig, ORIG_W, 1.0)
            m = make_pipeline(StandardScaler(), LogisticRegression(C=params["C"], max_iter=3000, class_weight="balanced", random_state=42))
            m.fit(X, y, logisticregression__sample_weight=sw)
            col = list(m.classes_).index(LABEL_REAL)
            pred = lambda Z, m=m, col=col: m.predict_proba(Z.astype(np.float32))[:, col]
        else:
            w = mlp_head.sample_weights((y == LABEL_REAL).astype(int), orig, ORIG_W)
            m = mlp_head.train(X, (y == LABEL_REAL).astype(np.float32), w, log=log, **params, **MLP_COMMON)
            pred = lambda Z, m=m: mlp_head.predict(m, Z)
        del X
        gc.collect()
        return m, pred

    def acc_at(y, p, t=0.5):
        return float(((p >= t) == (y == LABEL_REAL)).mean())

    # ── 1. 고르기 (검증 세트로만) ──
    pick_path = OUT / "pick.json"
    if a.start <= 1:
        log("\n── 1. 고르기: 생성기 8종을 빼고 학습 → 검증 세트로 비교")
        log(f"  뺀 생성기: {', '.join(HOLDOUT)}")
        tr = [r for r in man if r["split"] == "A" and r["variant"] in TRAIN_V and not (of(r) and not real(r) and r["generator"] in HOLDOUT)]
        dev = {}
        for v in ("orig", "kakao"):
            dev[f"기존 B · {v}"] = stack([r for r in man if r["variant"] == v and r["split"] == "B" and not of(r) and not ex(r)])
            dev[f"OpenFake B · {v}"] = stack([r for r in man if r["variant"] == v and r["split"] == "B" and of(r)
                                              and not (not real(r) and r["generator"] in HOLDOUT)])
            dev[f"빼 둔 8종 · {v}"] = stack([r for r in man if r["variant"] == v and of(r) and (
                (not real(r) and r["generator"] in HOLDOUT) or (real(r) and r["split"] == "B"))])
        for v in ("orig", "kakao"):  # exp021: 새로 받은 OpenFake test·reddit 의 B (최신 생성기 + 인터넷 사진)
            sel = [r for r in man if r["variant"] == v and r["split"] == "B" and r["source"] in NEWSRC]
            if sel:
                dev[f"OpenFake test·reddit B · {v}"] = stack(sel)
        for k, (X, y) in dev.items():
            log(f"  검증 {k}: {len(y)}장 (실사 {(y == LABEL_REAL).sum()}, AI {(y == LABEL_AI).sum()})")
        rows = []
        for name, (kind, params) in grid.items():
            log(f"\n  ▶ {name}")
            _, pred = fit(kind, params, tr)
            for k, (X, y) in dev.items():
                px, po = pred(X), p011(X)
                for combo, p in ((name, px), (f"011 + {name}", (px + po) / 2)):
                    rows.append({"후보": combo, "검증": k, **{f"t{t:.2f}": acc_at(y, p, t) for t in TH_GRID}})
        df = pd.DataFrame(rows)
        df.to_csv(OUT / "dev_all.csv", index=False)
        mean = df.groupby("후보", sort=False)[[f"t{t:.2f}" for t in TH_GRID]].mean()
        best_t = mean.idxmax(axis=1)
        tab = pd.DataFrame({"검증 점수 (기준 0.5)": mean["t0.50"], "최적 기준값": best_t.str[1:].astype(float),
                            "검증 점수 (최적 기준값)": mean.max(axis=1)})
        tab = tab.join(df[df.columns[:2].tolist() + ["t0.50"]].pivot_table(index="후보", columns="검증", values="t0.50", sort=False))
        tab = tab.sort_values("검증 점수 (최적 기준값)", ascending=False)
        best = tab.index[0]
        base = best.replace("011 + ", "")
        pick = {"candidate": best, "grid": base, "with_011": best.startswith("011 + "), "threshold": float(tab.loc[best, "최적 기준값"])}
        pick_path.write_text(json.dumps(pick, ensure_ascii=False, indent=2), encoding="utf-8")
        show = tab.copy()
        for c in show.columns:
            if c != "최적 기준값":
                show[c] = (show[c] * 100).round(1)
        txt = ["① 검증 세트 (정확도 %, 높은 순 · 시험 세트는 안 봄)", show.to_string(), f"\n→ 선택: {best} · 기준값 {pick['threshold']}"]
        (OUT / "dev.txt").write_text("\n".join(txt), encoding="utf-8")
        log("\n".join(txt))
    pick = json.loads(pick_path.read_text(encoding="utf-8"))

    # ── 2. 최종 학습 (생성기 전체) ──
    kind, params = GRID[pick["grid"]]
    final_dir = ML / "artifacts" / ("exp014_openfake_mid" if kind == "lr" else f"{a.tag}_mlp")
    if a.start <= 2:
        log(f"\n── 2. 최종 학습: {pick['grid']} (생성기 전체)")
        if kind == "lr":
            log("  로지스틱 회귀 = exp014b 와 같은 설정 → 이미 있는 exp014_openfake_mid 를 그대로 씀")
        else:
            tr = [r for r in man if r["split"] == "A" and r["variant"] in TRAIN_V]
            m, _ = fit(kind, params, tr)
            mlp_head.save(m, final_dir / "mlp.pt", name=f"{a.tag}_mlp", grid=pick["grid"], config=CFG_MID, orig_weight=ORIG_W, **MLP_COMMON)
            log(f"  저장: {final_dir / 'mlp.pt'}")
    if kind == "lr":
        h = joblib.load(final_dir / "head.joblib")["pipeline"]
        col = list(h.classes_).index(LABEL_REAL)
        pfinal = lambda X: h.predict_proba(X.astype(np.float32))[:, col]
    else:
        mfin = mlp_head.load(final_dir / "mlp.pt")
        pfinal = lambda X: mlp_head.predict(mfin, X)
    h014 = joblib.load(ML / "artifacts/exp014_openfake_mid/head.joblib")["pipeline"]
    c014 = list(h014.classes_).index(LABEL_REAL)
    p014 = lambda X: h014.predict_proba(X.astype(np.float32))[:, c014]
    t = pick["threshold"]
    new_name = f"{a.tag} ({pick['candidate']}, 기준 {t:g})"

    # ── 3. 시험 (한 번) ──
    log("\n── 3. 시험 (마지막에 한 번)")
    models = {"exp015 (011+014b)": (lambda X: (p011(X) + p014(X)) / 2, 0.5)}
    for ptag in ("exp020", "exp021", "exp022"):  # 이전 MLP 실험과도 비교
        prev = ROOT / f"_results/{ptag}/pick.json"
        if ptag == a.tag or not prev.exists() or not (ML / f"artifacts/{ptag}_mlp/mlp.pt").exists():
            continue
        pp = json.loads(prev.read_text(encoding="utf-8"))
        mp = mlp_head.load(ML / f"artifacts/{ptag}_mlp/mlp.pt")
        fp = (lambda X, mp=mp: (p011(X) + mlp_head.predict(mp, X)) / 2) if pp["with_011"] else (lambda X, mp=mp: mlp_head.predict(mp, X))
        models[f"{ptag} (기준 {pp['threshold']:g})"] = (fp, pp["threshold"])
    models[f"{a.tag} · 기준 0.5"] = ((lambda X: (p011(X) + pfinal(X)) / 2) if pick["with_011"] else pfinal, 0.5)
    models[new_name] = ((lambda X: (p011(X) + pfinal(X)) / 2) if pick["with_011"] else pfinal, t)
    rows = []

    def add(name, X, y, extra=None):
        from sklearn.metrics import roc_auc_score
        for mn, (f, th) in models.items():
            p = f(X)
            ok = (p >= th) == (y == LABEL_REAL)
            r = {"시험": name, "모델": mn, "n": len(y), "acc": float(ok.mean()),
                 "auc": float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan")}
            for en, mask in (extra or {}).items():
                r[en] = float(ok[mask].mean())
            rows.append(r)

    old = lambda r: not of(r) and not ex(r)
    for v in ("orig", "kakao"):
        for sn, f in (("기존 C", lambda r: r["split"] == "C" and old(r)), ("OpenFake val C", lambda r: r["split"] == "C" and of(r)),
                      ("D (DALL·E 3·Firefly)", lambda r: (r["split"] == "D" and not real(r)) or (r["split"] == "C" and real(r) and old(r))),
                      ("새 데이터 C (CoReBench·Qwen, AI 만)", lambda r: r["split"] == "C" and r["source"] in EXTRA)):
            sel = [r for r in man if r["variant"] == v and f(r)]
            if sel:
                add(f"{sn} · {v}", *stack(sel))
    for tag, lab in (("ai_test", LABEL_AI), ("galaxy", LABEL_REAL)):
        for vt in ("원본", "JPEG75"):
            f = FEATS / f"feats_{tag}_{vt}.npz"
            if f.exists():
                X = np.load(f)["X"]
                add(f"{tag} · {vt}", X, np.full(len(X), lab))
    trained_ids = {r["group_id"] for r in man if r["source"] in NEWSRC}  # exp021: 학습에 쓴 팀 시험 사진 → 시험에서 뺌
    if trained_ids:
        log(f"  OpenFake 시험: 학습에 쓴 사진 {len(trained_ids)}장은 빼고 나머지(학습 안 한 절반)로만 잼")
    for n in ("core", "reddit"):
        mf = REPO_ML / f"data/manifests/openfake_{n}.csv"
        if not mf.exists():
            continue
        rs = [r for r in read_manifest(mf) if (REPO_ML / r["path"]).exists()]
        held = np.array([r["group_id"] not in trained_ids for r in rs])
        y_all = np.array([int(r["label"]) for r in rs])
        y = y_all[held]
        docci = np.array(["docci" in r["generator"] for r in rs])[held]
        isreal = y == LABEL_REAL
        ovl = np.array([r["generator"] in OVERLAP for r in rs])[held]
        for vt in ("원본", "JPEG75"):
            f = FEATS / f"feats_openfake_{n}_{vt}.npz"
            if f.exists():
                X = np.load(f)["X"]
                if len(X) == len(y_all):
                    X = X[held]
                    add(f"OpenFake {n} · {vt}", X, y, {"DOCCI 실사 맞힘": docci, "AI 맞힘": y != LABEL_REAL} if n == "core" else None)
                    # 학습과 안 겹치는 생성기만 (처음 보는 생성기 · 공정한 숫자) / 겹치는 생성기만
                    # exp021 은 모든 생성기를 학습해서 나누지 않음
                    if n == "core" and not trained_ids:
                        for nm, m in (("안 겹치는 생성기", isreal | ~ovl), ("겹치는 생성기", isreal | ovl)):
                            add(f"OpenFake core {nm} · {vt}", X[m], y[m])
        if n == "core":  # 생성기별 (원본)
            f = FEATS / "feats_openfake_core_원본.npz"
            if f.exists() and len(np.load(f)["X"]) == len(y_all):
                X = np.load(f)["X"][held]
                gens = np.array([r["generator"] for r in rs])[held]
                per = []
                for gname in sorted(set(gens)):
                    msk = gens == gname
                    per.append({"생성기·출처": gname, "n": int(msk.sum()),
                                **{mn: round(acc_at(y[msk], fn(X[msk]), th) * 100, 1) for mn, (fn, th) in models.items()}})
                pd.DataFrame(per).to_csv(OUT / "openfake_core_by_generator.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "all_tests.csv", index=False)
    acc = df.pivot_table(index="시험", columns="모델", values="acc", sort=False)[list(models)]
    auc = df.pivot_table(index="시험", columns="모델", values="auc", sort=False)[list(models)]
    grp = {"우리 시험": [i for i in acc.index if i.startswith(("기존", "D "))],
           "내 폴더": [i for i in acc.index if i.startswith(("ai_test", "galaxy"))],
           "OpenFake test": [i for i in acc.index if i.startswith(("OpenFake core ·", "OpenFake reddit"))]}
    gm = pd.DataFrame({k: acc.loc[ix].mean() for k, ix in grp.items() if ix})
    gm["평균"] = gm.mean(axis=1)
    cols = [c for c in ("acc", "DOCCI 실사 맞힘", "AI 맞힘", "auc") if c in df.columns]
    core = df[df["시험"] == "OpenFake core · 원본"].set_index("모델")[cols]
    txt = [(OUT / "dev.txt").read_text(encoding="utf-8") if (OUT / "dev.txt").exists() else "", "",
           "② 묶음별 평균 정확도", (gm * 100).round(1).to_string(), "",
           "③ OpenFake core 원본 (처음 보는 최신 생성기)", core.round(3).to_string(), "",
           "④ 모든 시험 정확도", (acc * 100).round(1).to_string(), "", "⑤ AUC", auc.round(3).to_string()]
    log("\n".join(txt[2:7]))

    # ── 4. 서버용 ONNX ──
    log("\n── 4. 서버용 ONNX (기준값을 파일 안에)")
    heads = (["exp011_jpeghist"] if pick["with_011"] else []) + [final_dir.name]
    (ML / f"configs/{a.tag}_final.yaml").write_text("\n".join([
        f"# 실험 {a.tag[3:]} — 서버용 ({pick['candidate']}, 기준값 {t:g}) (run_exp018.py --tag {a.tag} 가 만듦)",
        "# CLIP ViT-L/14(중간층) + 판단층 평균 · 기준값은 검증 세트로 고르고 파일 안에서 0.5 로 옮김 → backend 그대로",
        f"name: {a.tag}_final", "seed: 42", "image_size: 224", f"threshold: {t}", "members:",
        f"  - config: {CFG_MID}", f"    heads: [{', '.join(heads)}]"]) + "\n", encoding="utf-8")
    run(["scripts/06b_export_fusion.py", "--config", f"configs/{a.tag}_final.yaml"], OUT / "export.txt")
    run(["scripts/check_onnx.py", "--onnx", f"artifacts/{a.tag}_final/detector.onnx", "--ai", str(ROOT / "ai_test"),
         "--real", str(ROOT / "_galaxy_split_mix" / "holdout"), "--auto", str(ROOT / "photos")], OUT / "check_onnx.txt")
    txt += ["", "⑥ ONNX 점검", (OUT / "check_onnx.txt").read_text(encoding="utf-8")]
    (OUT / "summary.txt").write_text("\n".join(txt), encoding="utf-8")
    log(f"\n끝! {OUT / 'summary.txt'} → 채팅에 '끝났어' 라고 보내 주세요")


if __name__ == "__main__":
    main()
