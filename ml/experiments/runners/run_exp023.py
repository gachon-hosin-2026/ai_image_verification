# exp023 — 팀 시험 폴더(186장) 전체도 학습 · 서비스용 최종판
# 바꾼 것: 데이터 하나 (exp022 데이터 + 팀 시험 폴더 ai·kakao-ai·real·kakao-real 전체, 사진마다 편향 제거 10버전)
#   - 팀 폴더는 이제 학습에 쓰므로 시험이 아님 (참고로만 봄)
#   - 공정한 시험: 앱 AI 시험용 20%(team_test/app_ai_holdout) · OpenFake 학습 안 한 절반 · ai_test · 갤럭시 · 기존 C·D
#   - 처음 보는 생성기 일반화는 exp020 의 90.9% 를 씀
# 실행: python run_exp023.py   (중간부터: --from N) · 시간: 약 1.5~2.5시간
# 결과: _results/exp023/summary.txt · 서버 파일: ml/artifacts/exp023_final/detector.onnx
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
OUT = ROOT / "_results" / "exp023"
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
    old = [r for r in old if r["source"] != "team_folder"]
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(old + new)
    log(f"  {dst.name}: {len(old)} + 팀 폴더 {len(new)} = {len(old) + len(new)}줄")


def main() -> None:
    if not sys.flags.utf8_mode:
        sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=1)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    names = ("base", "normalized", "augmented")

    if step(1, "준비 확인", a.start):
        checks = {
            "exp022 결과 (pick.json)": (ROOT / "_results/exp022/pick.json").exists(),
            "exp022 학습 목록 (augmented.csv 에 app_ai)": "app_ai" in (MAN / "augmented.csv").read_text(encoding="utf-8"),
            "새 스크립트 00_add_team_folder.py": (ML / "scripts/00_add_team_folder.py").exists(),
            "팀 시험 폴더 team_test/realtest": TEAM.exists(),
            "앱 AI 시험용 team_test/app_ai_holdout": HOLD.exists(),
        }
        for k, v in checks.items():
            log(f"  {'' if v else ''} {k}")
        if not all(checks.values()):
            sys.exit("준비가 덜 됐어요 (화면을 보내 주세요)")
        for n in names:  # exp022 학습 목록 보관 (다시 실행해도 이 보관본에서 시작)
            b = MAN / f"{n}_exp022.csv"
            if not b.exists():
                if "team_folder" in (MAN / f"{n}.csv").read_text(encoding="utf-8"):
                    sys.exit(f"{n}.csv 에 이미 팀 폴더가 있는데 {b.name} 가 없어요 (채팅에 알려 주세요)")
                shutil.copy(MAN / f"{n}.csv", b)
                log(f"  보관: {n}.csv → {b.name}")

    if step(2, "팀 시험 폴더 전체 → 편향 제거 10버전 (학습용)", a.start):
        run(["scripts/00_add_team_folder.py", "--team-test", str(TEAM)], tee=OUT / "add_team.txt")

    if step(3, "02·03 — 새 사진만 (가운데 256 자르기 → 변형 6종)", a.start):
        run(["scripts/02_normalize.py", "--manifest", "data/manifests/team_folder.csv", "--out-dir", "data/processed/normalized",
             "--size", "256", "--out-manifest", "data/manifests/team_folder_norm.csv"])
        run(["scripts/03_augment.py", "--manifest", "data/manifests/team_folder_norm.csv", "--out-dir", "data/processed/augmented",
             "--out-manifest", "data/manifests/team_folder_aug.csv"])

    if step(4, "학습 목록에 합치기 (exp022 목록 + 팀 폴더)", a.start):
        for n, add in zip(names, ("team_folder.csv", "team_folder_norm.csv", "team_folder_aug.csv")):
            merge(MAN / f"{n}.csv", MAN / f"{n}_exp022.csv", MAN / add)

    if step(5, "04 — CLIP 중간층 특징 (새 사진만 · 몇 분)", a.start):
        run(["scripts/04_extract_features.py", "--config", "configs/exp014_openfake_mid.yaml"])

    if step(6, f"기준값 고르기 → 최종 MLP 학습 → 시험 → 서버 파일 ({MLP_NAME})", a.start):
        run(["run_exp018.py", "--tag", "exp023", "--only", MLP_NAME], cwd=ROOT, tee=OUT / "train_eval.txt")

    if step(7, "앱 AI 시험용 20% (공정한 시험) + 팀 폴더 (학습에 씀, 참고만) — exp022 vs exp023", a.start):
        res = []
        for tag in ("exp022", "exp023"):
            onnx = ML / f"artifacts/{tag}_final/detector.onnx"
            if not onnx.exists():
                log(f"  {onnx} 없음 → 건너뜀")
                continue
            t = OUT / f"team_{tag}.txt"
            run(["scripts/check_onnx.py", "--onnx", str(onnx), "--ai", str(HOLD), str(TEAM / "ai"), str(TEAM / "kakao-ai"),
                 "--real", str(TEAM / "real"), str(TEAM / "kakao-real"), "--list"], tee=t)
            res += [f"[{tag}]", t.read_text(encoding="utf-8")]
        s = OUT / "summary.txt"
        old = s.read_text(encoding="utf-8") if s.exists() else ""
        s.write_text(old + "\n\n⑦ 앱 AI 시험용 20% (공정) + 팀 폴더 (exp023 은 학습에 씀 → 참고만) (원본 / JPEG75)\n" + "\n".join(res), encoding="utf-8")
        log(f"\n끝! {s} → 채팅에 '끝났어' 라고 보내 주세요")


if __name__ == "__main__":
    main()
