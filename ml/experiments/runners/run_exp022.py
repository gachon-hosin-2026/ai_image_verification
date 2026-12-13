# exp022 — 팀원이 앱(Gemini·ChatGPT)으로 만든 최신 AI 사진을 학습에 추가 · 서비스용
# 바꾼 것: 데이터 하나 (exp021 데이터 + 팀 Drive realtest/"ai image" 폴더 사진)
#   - 팀 시험 폴더(team_test/realtest)와 같은·비슷한 사진은 자동으로 뺌
#   - 20% 는 시험용으로 떼어 둠(team_test/app_ai_holdout) → 서버와 똑같이 check_onnx 로 시험
#   - 나머지는 사진마다 편향 제거 10버전 (폰 사진처럼) → 02·03 은 새 사진만 처리해서 빠름
#   - MLP 설정·검증 방식은 exp021 과 같음, 기준값만 다시 고름
# 준비: Drive realtest/ai image 폴더를 받아 압축을 풀어 C:\Dev\ml_work\team_test\app_ai_train 에 사진이 바로 보이게
# 실행: python run_exp022.py   (중간부터: --from N) · 시간: 약 1.5~2.5시간
# 결과: _results/exp022/summary.txt · 서버 파일: ml/artifacts/exp022_final/detector.onnx
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ML = ROOT / "ml"
OUT = ROOT / "_results" / "exp022"
TEAM = ROOT / "team_test" / "realtest"
SRC = ROOT / "team_test" / "app_ai_train"
HOLD = ROOT / "team_test" / "app_ai_holdout"
MAN = ML / "data/manifests"
MLP_NAME = "MLP h1024 d0.3 wd1e-3"
os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"


def log(m: str) -> None:
    print(m, flush=True)


def run(args: list[str], cwd: Path = ML, tee: Path | None = None) -> None:
    log(f"  $ python {' '.join(args)}")
    if tee is None:
        rc = subprocess.run([sys.executable, *args], cwd=cwd).returncode
    else:
        with open(tee, "w", encoding="utf-8") as f:
            p = subprocess.Popen([sys.executable, *args], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace")
            for line in p.stdout:
                print(line, end="", flush=True)
                f.write(line)
            rc = p.wait()
    if rc != 0:
        sys.exit(f"실패: {' '.join(args[:3])} (화면을 캡처해서 보내 주세요. 고친 뒤 --from 으로 이 단계부터 다시)")


def step(n: int, title: str, start: int) -> bool:
    log(f"\n── {n}. {title}" + (" (건너뜀)" if n < start else f"  [{time.strftime('%H:%M:%S')}]"))
    return n >= start


def read(p: Path) -> tuple[list[str], list[dict]]:
    with open(p, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)


def merge(dst: Path, keep_from: Path, add: Path) -> None:
    fields, old = read(keep_from)
    _, new = read(add)
    old = [r for r in old if r["source"] != "app_ai"]
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(old + new)
    log(f"  {dst.name}: {len(old)} + 앱 AI {len(new)} = {len(old) + len(new)}줄")


def main() -> None:
    if not sys.flags.utf8_mode:
        sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=1)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    names = ("base", "normalized", "augmented")

    if step(1, "준비 확인", a.start):
        n_img = len([p for p in SRC.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")]) if SRC.exists() else 0
        checks = {
            f"앱 AI 사진 폴더 team_test/app_ai_train (지금 {n_img}장)": n_img >= 20,
            "exp021 결과 (pick.json)": (ROOT / "_results/exp021/pick.json").exists(),
            "새 스크립트 00_add_app_ai.py": (ML / "scripts/00_add_app_ai.py").exists(),
            "팀 시험 폴더 team_test/realtest": TEAM.exists(),
        }
        for k, v in checks.items():
            log(f"  {'' if v else ''} {k}")
        if not all(checks.values()):
            sys.exit("준비가 덜 됐어요 (화면을 보내 주세요)")
        for n in names:  # exp021 학습 목록 보관 (다시 실행해도 이 보관본에서 시작)
            b = MAN / f"{n}_exp021.csv"
            if not b.exists():
                if "app_ai" in (MAN / f"{n}.csv").read_text(encoding="utf-8"):
                    sys.exit(f"{n}.csv 에 이미 앱 AI 가 있는데 {b.name} 가 없어요 (채팅에 알려 주세요)")
                shutil.copy(MAN / f"{n}.csv", b)
                log(f"  보관: {n}.csv → {b.name}")

    if step(2, "앱 AI 사진 → 팀 시험과 같은 사진 빼기 → 20% 시험용 · 80% 편향 제거 10버전", a.start):
        run(["scripts/00_add_app_ai.py", "--src", str(SRC), "--team-test", str(TEAM), "--holdout-dir", str(HOLD)], tee=OUT / "add_app_ai.txt")

    if step(3, "02·03 — 새 사진만 (가운데 256 자르기 → 변형 6종)", a.start):
        run(["scripts/02_normalize.py", "--manifest", "data/manifests/app_ai.csv", "--out-dir", "data/processed/normalized",
             "--size", "256", "--out-manifest", "data/manifests/app_ai_norm.csv"])
        run(["scripts/03_augment.py", "--manifest", "data/manifests/app_ai_norm.csv", "--out-dir", "data/processed/augmented",
             "--out-manifest", "data/manifests/app_ai_aug.csv"])

    if step(4, "학습 목록에 합치기 (exp021 목록 + 앱 AI)", a.start):
        for n, add in zip(names, ("app_ai.csv", "app_ai_norm.csv", "app_ai_aug.csv")):
            merge(MAN / f"{n}.csv", MAN / f"{n}_exp021.csv", MAN / add)

    if step(5, "04 — CLIP 중간층 특징 (새 사진만 · 몇 분)", a.start):
        run(["scripts/04_extract_features.py", "--config", "configs/exp014_openfake_mid.yaml"])

    if step(6, f"기준값 고르기 → 최종 MLP 학습 → 시험 → 서버 파일 ({MLP_NAME})", a.start):
        run(["run_exp018.py", "--tag", "exp022", "--only", MLP_NAME], cwd=ROOT, tee=OUT / "train_eval.txt")

    if step(7, "팀 시험 폴더 + 앱 AI 시험용 20% — exp021 vs exp022", a.start):
        res = []
        for tag in ("exp021", "exp022"):
            onnx = ML / f"artifacts/{tag}_final/detector.onnx"
            if not onnx.exists():
                log(f"  {onnx} 없음 → 건너뜀")
                continue
            t = OUT / f"team_{tag}.txt"
            run(["scripts/check_onnx.py", "--onnx", str(onnx), "--ai", str(TEAM / "ai"), str(TEAM / "kakao-ai"), str(HOLD),
                 "--real", str(TEAM / "real"), str(TEAM / "kakao-real"), "--list"], tee=t)
            res += [f"[{tag}]", t.read_text(encoding="utf-8")]
        s = OUT / "summary.txt"
        old = s.read_text(encoding="utf-8") if s.exists() else ""
        s.write_text(old + "\n\n⑦ 팀 시험 폴더 + 앱 AI 시험용 (원본 = 폴더 그대로, JPEG75 = 한 번 더 압축)\n" + "\n".join(res), encoding="utf-8")
        log(f"\n끝! {s} → 채팅에 '끝났어' 라고 보내 주세요")


if __name__ == "__main__":
    main()
