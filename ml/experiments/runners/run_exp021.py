# exp021 — "구할 수 있는 건 전부 학습" · 서비스용
# 바꾼 것: 데이터 하나 (exp020 데이터 + OpenFake 더)
#   1. OpenFake core/test 의 최신 생성기 20종 (GPT Image 2·1.5, Nano Banana Pro, Seedream 5, Midjourney 7, Recraft v3,
#      Halfmoon, Veo 3, Sora 2 …) + DOCCI 실사  → 팀 시험 목록은 절반만 학습, 나머지 절반이 시험 / 새로 받은 사진은 학습
#   2. OpenFake reddit/test (인터넷에 실제로 퍼진 실사·AI)              → 같은 방식
#   3. OpenFake core/train 의 상용 실사형 생성기 더 (gpt-image-1, Imagen 3·4, Nano Banana 2, Seedream 4, Grok …)
#      → 팀 폴더에서 놓친 "평범한 실사 장면(풍경·바다·하늘·실내·제품)" AI 사진을 더 배우게
#   - MLP 설정(h1024 d0.3 wd1e-3)·편향 제거·검증 방식은 exp020 과 같음, 기준값만 검증 세트로 다시 고름
# 시험: OpenFake core·reddit 의 "학습 안 한 절반" · 새 데이터 C · 기존 C·D · ai_test · 갤럭시 · 팀 시험 폴더
#   이제 모든 생성기를 학습하므로 "처음 보는 생성기" 숫자는 exp020 의 90.9% 를 일반화 근거로 씀
# 실행: python run_exp021.py   (끊기면 같은 명령 또는 --from N) · 결과: _results/exp021/summary.txt
# 시간: 받기 3~8시간 + 처리·특징 3~5시간 + 학습·시험 1~2시간 (밤새 켜 두기)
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
REPO_ML = Path(r"C:\Dev\ai_image_verification\ml")
OUT = ROOT / "_results" / "exp021"
TEAM = ROOT / "team_test" / "realtest"
MLP_NAME = "MLP h1024 d0.3 wd1e-3"
# 팀 폴더에서 놓친 "평범한 실사 장면" 을 채울 상용·실사형 생성기 (OpenFake core/train)
TRAIN_MORE = ["gpt-image-1", "imagen-4.0", "imagen-3.0-002", "nano-banana-2", "seedream-v4.0", "seedream-v4.5",
              "grok-imagine", "grok-2-image-1212", "flux-1.1-pro", "midjourney-6", "ideogram-3.0", "dalle-3", "mystic",
              "hidream-i1-full", "qwen-image", "flux.2-dev", "flux-amateursnapshotphotos", "amateur-photography-v6",
              "flux-realism", "wan-video-2.2"]
os.environ["PYTHONUTF8"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"


def log(m: str) -> None:
    print(m, flush=True)


def run(args: list[str], cwd: Path = ML, tee: Path | None = None) -> None:
    log(f"  $ python {' '.join(args)}")
    if tee is None:
        rc = subprocess.run([sys.executable, *args], cwd=cwd).returncode
    else:
        with open(tee, "a", encoding="utf-8") as f:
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
    base20 = ML / "data/manifests/base_exp020.csv"
    raw = ML / "data/raw/openfake"

    if step(1, "준비 확인", a.start):
        free_gb = shutil.disk_usage(ROOT).free / 1e9
        txt = base.read_text(encoding="utf-8") if base.exists() else ""
        checks = {
            f"디스크 여유 100GB 이상 (지금 {free_gb:.0f}GB)": free_gb >= 100,
            "exp020 학습 목록 (base.csv 에 corebench)": "corebench" in txt or base20.exists(),
            "exp020 결과 (pick.json)": (ROOT / "_results/exp020/pick.json").exists(),
            "새 스크립트 00_add_openfake_more.py": (ML / "scripts/00_add_openfake_more.py").exists(),
            "run_exp018.py exp021 지원 (NEWSRC)": "NEWSRC" in (ROOT / "run_exp018.py").read_text(encoding="utf-8"),
            "팀 저장소 OpenFake 시험 목록": all((REPO_ML / f"data/manifests/openfake_{n}.csv").exists() for n in ("core", "reddit")),
            "팀 시험 폴더 team_test/realtest": TEAM.exists(),
        }
        for k, v in checks.items():
            log(f"  {'' if v else ''} {k}")
        if not all(checks.values()):
            sys.exit("준비가 덜 됐어요 (화면을 보내 주세요)")
        if not base20.exists():
            if "openfake_test" in txt:
                sys.exit("base.csv 에 이미 exp021 데이터가 있는데 base_exp020.csv 가 없어요 (채팅에 알려 주세요)")
            shutil.copy(base, base20)
            log("  보관: base.csv → base_exp020.csv (exp020 학습 데이터)")
        # 팀 저장소에서 이미 받은 시험 묶음 목록을 가져옴 → 같은 묶음을 다시 받지 않음
        raw.mkdir(parents=True, exist_ok=True)
        for n in ("index_core_test.json", "state_core_test.json", "index_reddit_test.json", "state_reddit_test.json"):
            src, dst = REPO_ML / "data/raw/openfake" / n, raw / n
            if src.exists() and not dst.exists():
                shutil.copy(src, dst)
                log(f"  복사: {n}")

    if step(2, "OpenFake core/test 최신 생성기 더 받기 (약 40GB 내려받음 · 끊기면 다시 실행하면 이어서)", a.start):
        run(["scripts/00_download_openfake.py", "--config", "core", "--split", "test", "--per-model", "1000", "--per-real", "2000",
             "--max-gb", "45", "--manifest", "data/manifests/openfake_core_more.csv"], tee=OUT / "download.txt")

    if step(3, "OpenFake core/train 상용 실사형 생성기 더 받기 (최대 35GB)", a.start):
        run(["scripts/00_download_openfake.py", "--config", "core", "--split", "train", "--per-model", "2500", "--per-real", "9000",
             "--models", ",".join(TRAIN_MORE), "--max-gb", "35", "--manifest", "data/manifests/openfake_train.csv"], tee=OUT / "download.txt")

    if step(4, "OpenFake reddit 받기 (최대 15GB)", a.start):
        run(["scripts/00_download_openfake.py", "--config", "reddit", "--split", "test", "--per-model", "3000", "--per-real", "3000",
             "--max-gb", "15", "--manifest", "data/manifests/openfake_reddit_more.csv"], tee=OUT / "download.txt")

    if step(5, "편향 제거 v2 → 학습 목록에 추가 (exp020 데이터에서 다시 시작)", a.start):
        shutil.copy(base20, base)
        run(["scripts/00_add_openfake_more.py"], tee=OUT / "add_more.txt")

    if step(6, "02 — 가운데 256 자르기", a.start):
        run(["scripts/02_normalize.py", "--manifest", "data/manifests/base.csv", "--out-dir", "data/processed/normalized", "--size", "256"])

    if step(7, "03 — 유통 경로 변형 6종 (1~2시간)", a.start):
        run(["scripts/03_augment.py", "--manifest", "data/manifests/normalized.csv", "--out-dir", "data/processed/augmented"])

    if step(8, "04 — CLIP 중간층 특징 (새 사진만 · 2~4시간)", a.start):
        run(["scripts/04_extract_features.py", "--config", "configs/exp014_openfake_mid.yaml"])

    if step(9, f"기준값 고르기 → 최종 MLP 학습 → 시험 → 서버 파일 ({MLP_NAME})", a.start):
        run(["run_exp018.py", "--tag", "exp021", "--only", MLP_NAME], cwd=ROOT, tee=OUT / "train_eval.txt")

    if step(10, "팀 시험 폴더 (실제 사용 환경: 카톡·폰·ChatGPT·Gemini) — exp020 vs exp021", a.start):
        res = []
        for tag in ("exp020", "exp021"):
            onnx = ML / f"artifacts/{tag}_final/detector.onnx"
            if not onnx.exists():
                log(f"  {onnx} 없음 → 건너뜀")
                continue
            t = OUT / f"team_{tag}.txt"
            t.unlink(missing_ok=True)
            run(["scripts/check_onnx.py", "--onnx", str(onnx), "--ai", str(TEAM / "ai"), str(TEAM / "kakao-ai"),
                 "--real", str(TEAM / "real"), str(TEAM / "kakao-real"), "--list"], tee=t)
            res += [f"[{tag}]", t.read_text(encoding="utf-8")]
        s = OUT / "summary.txt"
        old = s.read_text(encoding="utf-8") if s.exists() else ""
        s.write_text(old + "\n\n⑦ 팀 시험 폴더 (원본 = 폴더 그대로, JPEG75 = 한 번 더 압축)\n" + "\n".join(res), encoding="utf-8")
        log(f"\n끝! {s} → 채팅에 '끝났어' 라고 보내 주세요")


if __name__ == "__main__":
    main()
