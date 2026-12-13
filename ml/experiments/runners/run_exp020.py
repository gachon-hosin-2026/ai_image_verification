# exp020b — 최신 상용 생성기 추가 (T2I-CoReBench-Images + Qwen-Image-Bench) + exp018·019 의 MLP · 서비스용
# 바꾼 것: 데이터 하나 (exp019 데이터 + 최신 상용 생성기 AI 이미지)
#   - CoReBench: 23개 모델 × 5개 범주(R-CR·R-BR·C-MR·C-MI·R-RR) × 90 프롬프트 × 2장 ≈ 모델당 900장
#   - Qwen-Image-Bench: 18개 모델 × 글자·디자인 뺀 프롬프트(약 600) × 1장 (gpt-image-2 포함)
#   - 프롬프트 기준으로 A 75% · B 10% · C 15% (C = 새 데이터 시험: 학습한 생성기를 새 장면에서도 잡나)
#   - OpenFake test 와 겹치는 생성기(gpt-image-2·1.5, Nano Banana Pro, Seedream 5, FLUX.2-klein-9B, Z-Image-Turbo)도 학습
#     → OpenFake test 는 "안 겹치는 생성기"(공정한 일반화)와 "겹치는 생성기"로 나눠 보고
#   - MLP 설정(h1024 d0.3 wd1e-3)·검증 방식·전처리는 exp018·019 와 같음, 기준값만 검증 세트로 다시 고름
# 시험: 새 데이터 C · OpenFake test(안 겹침/겹침) · 기존 C·D · ai_test · 갤럭시 · 팀 시험 폴더(team_test/realtest)
# 실행: python run_exp020.py   (중간부터: --from 3 등) · 시간: 받기 3~6시간 + 처리·특징 3~5시간 + 학습·시험 1시간
# 결과: _results/exp020/summary.txt · 서버 파일: ml/artifacts/exp020_final/detector.onnx
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ML = ROOT / "ml"
OUT = ROOT / "_results" / "exp020"
TEAM = ROOT / "team_test" / "realtest"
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


def main() -> None:
    if not sys.flags.utf8_mode:
        sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", type=int, default=1)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    base = ML / "data/manifests/base.csv"
    base19 = ML / "data/manifests/base_exp019.csv"

    if step(1, "준비 확인", a.start):
        free_gb = shutil.disk_usage(ROOT).free / 1e9
        txt = base.read_text(encoding="utf-8") if base.exists() else ""
        checks = {
            f"디스크 여유 150GB 이상 (지금 {free_gb:.0f}GB)": free_gb >= 150,
            "exp019 학습 목록 (base.csv 에 OpenFake)": "openfake" in txt or base19.exists(),
            "exp019 결과 (MLP)": (ROOT / "_results/exp019/pick.json").exists(),
            "새 스크립트 00_get_extra_ai.py · 00_add_extra_ai.py": all((ML / f"scripts/{n}").exists() for n in ("00_get_extra_ai.py", "00_add_extra_ai.py")),
            "run_exp018.py 새 시험 지원": "OVERLAP" in (ROOT / "run_exp018.py").read_text(encoding="utf-8"),
            "팀 시험 폴더 team_test/realtest": TEAM.exists(),
        }
        for k, v in checks.items():
            log(f"  {'' if v else ''} {k}")
        if not all(checks.values()):
            sys.exit("준비가 덜 됐어요 (화면을 보내 주세요)")
        if not base19.exists():
            if "corebench" in txt or "qwenbench" in txt:
                sys.exit("base.csv 에 이미 새 데이터가 있는데 base_exp019.csv 가 없어요 (채팅에 알려 주세요)")
            shutil.copy(base, base19)
            log("  보관: base.csv → base_exp019.csv (exp019 학습 데이터)")

    if step(2, "CoReBench·Qwen-Image-Bench 받기 (3~6시간 · 끊기면 다시 실행하면 이어서)", a.start):
        run(["scripts/00_get_extra_ai.py"], tee=OUT / "get_extra.txt")

    if step(3, "편향 제거 v2 → 학습 목록에 추가 (exp019 데이터에서 다시 시작)", a.start):
        shutil.copy(base19, base)
        run(["scripts/00_add_extra_ai.py", "--pre-jpeg-prob", "0.9"], tee=OUT / "add_extra.txt")

    if step(4, "02 — 가운데 256 자르기", a.start):
        run(["scripts/02_normalize.py", "--manifest", "data/manifests/base.csv", "--out-dir", "data/processed/normalized", "--size", "256"])

    if step(5, "03 — 유통 경로 변형 6종 (1~2시간)", a.start):
        run(["scripts/03_augment.py", "--manifest", "data/manifests/normalized.csv", "--out-dir", "data/processed/augmented"])

    if step(6, "04 — CLIP 중간층 특징 (새 사진만 · 2~3시간)", a.start):
        run(["scripts/04_extract_features.py", "--config", "configs/exp014_openfake_mid.yaml"])

    if step(7, f"기준값 고르기 → 최종 MLP 학습 → 시험 → 서버 파일 ({MLP_NAME})", a.start):
        run(["run_exp018.py", "--tag", "exp020", "--only", MLP_NAME], cwd=ROOT, tee=OUT / "train_eval.txt")

    if step(8, "팀 시험 폴더 (실제 사용 환경: 카톡·폰·ChatGPT·Gemini) — exp019 vs exp020", a.start):
        res = []
        for tag in ("exp019", "exp020"):
            onnx = ML / f"artifacts/{tag}_final/detector.onnx"
            if not onnx.exists():
                log(f"  {onnx} 없음 → 건너뜀")
                continue
            run(["scripts/check_onnx.py", "--onnx", str(onnx), "--ai", str(TEAM / "ai"), str(TEAM / "kakao-ai"),
                 "--real", str(TEAM / "real"), str(TEAM / "kakao-real")], tee=OUT / f"team_{tag}.txt")
            res += [f"[{tag}]", (OUT / f"team_{tag}.txt").read_text(encoding="utf-8")]
        s = OUT / "summary.txt"
        old = s.read_text(encoding="utf-8") if s.exists() else ""
        s.write_text(old + "\n\n⑦ 팀 시험 폴더 (원본 = 폴더 그대로, JPEG75 = 한 번 더 압축)\n" + "\n".join(res), encoding="utf-8")
        log(f"\n끝! {s} → 채팅에 '끝났어' 라고 보내 주세요")


if __name__ == "__main__":
    main()
