# 부하 테스트 실행기 — 서버를 따로 띄우고 동시 사용자 수를 바꿔 가며 k6 를 돌림
# 1. 시험용 서버: backend 를 별도 포트로 띄움 (평소 .env 는 그대로, 아래 값만 환경 변수로 덮어씀)
#    - --mode production (기본): USE_MOCK_PIPELINE=false → 실제 서비스와 같은 Stage 0~5 (점수 방식은 SCORE_MODE, 기본 meta)
#    - --mode mock: USE_MOCK_PIPELINE=true + MOCK_STAGE3=true → Stage 1·2·3 진짜 계산, 점수만 Mock (예전 측정 방식)
#    - 동시 분석 수 제한(MAX_CONCURRENT_ANALYSES·MAX_QUEUED_ANALYSES)은 .env 값 그대로 → 결과 CSV 에 같이 기록
#    - CACHE_MATCH=off : 같은 사진도 매번 새로 분석 / RATE_LIMIT_PER_MIN=0 : IP 제한 끔 / ACCESS_KEY 비움
#    - DB 는 임시 SQLite → 평소 app.db 에 기록이 섞이지 않음
# 2. 시험 사진: manifest 에서 실사·AI 를 섞어 골라 임시 폴더에 복사 (큰 폰 사진 크기 포함)
# 3. 동시 사용자(VU) 수마다 k6 를 돌리고, 그동안 서버 프로세스의 최대 메모리·평균 CPU 를 잼
# 4. 결과: results/<label>.csv 에 한 줄씩 추가 (커밋) + 화면 표
# 5. 끝나면 서버를 끄고, 이번 시험이 만든 결과 이미지(static/results/<id>_*) 를 지움
#
# 필요: k6 (winget install GrafanaLabs.k6), backend 패키지 + psutil
# 사용 예 (저장소 루트, ml/.venv 처럼 backend 패키지가 있는 파이썬):
#   python infra/loadtest/run_loadtest.py --label hosun-pc-prod --vus 1,2,4,8,16 --duration 60s
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
HERE = Path(__file__).resolve().parent
RESULTS_DIR = BACKEND / "app" / "static" / "results"
FIELDS = ["time", "label", "cpu", "logical_cores", "model_file", "vus", "duration", "images", "reqs", "rps",
          "ok_rate", "med_ms", "p95_ms", "max_ms", "server_mem_peak_mb", "server_mem_idle_mb", "server_cpu_avg",
          "mode", "max_concurrent"]


def find_k6() -> str:
    for c in (shutil.which("k6"), r"C:\Program Files\k6\k6.exe"):
        if c and Path(c).exists():
            return c
    sys.exit("k6 가 없습니다: winget install GrafanaLabs.k6")


# 시험 사진 고르기: manifest 마다 실사·AI 를 반반, 경로가 있는 것만
def pick_images(manifests: list[str], n: int, seed: int, out: Path) -> list[str]:
    rng = random.Random(seed)
    rows = []
    for m in manifests:
        with open(ROOT / "ml" / m if not Path(m).is_absolute() else m, newline="", encoding="utf-8") as f:
            rows += [r for r in csv.DictReader(f) if (ROOT / "ml" / r["path"]).exists()]
    if not rows:
        sys.exit("시험 사진이 없습니다. ml/scripts/00_download_openfake.py 로 먼저 받으세요")
    real = [r for r in rows if r["label"] == "1"]
    ai = [r for r in rows if r["label"] == "0"]
    chosen = rng.sample(real, min(len(real), n // 2)) + rng.sample(ai, min(len(ai), n - n // 2))
    names = []
    for i, r in enumerate(chosen):
        src = ROOT / "ml" / r["path"]
        name = f"{i:03d}{src.suffix.lower()}"
        shutil.copyfile(src, out / name)
        names.append(name)
    (out / "list.txt").write_text("\n".join(names), encoding="utf-8")
    return names


def wait_ready(url: str, timeout: float = 120) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=5) as r:
                return json.loads(r.read())
        except Exception:
            time.sleep(1)
    raise RuntimeError("서버가 켜지지 않음")


# 서버 프로세스(자식 포함) 메모리·CPU 를 0.5초마다 기록
class Sampler(threading.Thread):
    def __init__(self, pid: int):
        super().__init__(daemon=True)
        self.proc = psutil.Process(pid)
        self.stop_flag = threading.Event()
        self.peak = 0.0
        self.cpu: list[float] = []
        self._cache: dict[int, psutil.Process] = {}

    # 같은 프로세스는 같은 객체로 (cpu_percent 는 "지난번 호출 이후" 값이라 객체를 새로 만들면 0 이 됨)
    # Windows venv 의 python.exe 는 실제 파이썬을 자식으로 띄우므로 자식까지 포함
    def procs(self):
        try:
            found = [self.proc] + self.proc.children(recursive=True)
        except psutil.Error:
            return []
        return [self._cache.setdefault(p.pid, p) for p in found]

    def run(self) -> None:
        for p in self.procs():
            p.cpu_percent(None)
        while not self.stop_flag.wait(0.5):
            mem, cpu = 0.0, 0.0
            for p in self.procs():
                try:
                    mem += p.memory_info().rss / 1e6
                    cpu += p.cpu_percent(None)
                except psutil.Error:
                    pass
            self.peak = max(self.peak, mem)
            self.cpu.append(cpu / psutil.cpu_count())


def server_mem(pid: int) -> float:
    p = psutil.Process(pid)
    return sum(x.memory_info().rss for x in [p] + p.children(recursive=True)) / 1e6


def main() -> None:
    ap = argparse.ArgumentParser(description="분석 API 부하 테스트 (k6)")
    ap.add_argument("--label", required=True, help="결과 파일 이름 (results/<label>.csv)")
    ap.add_argument("--vus", default="1,2,4,8", help="동시 사용자 수 목록")
    ap.add_argument("--duration", default="60s")
    ap.add_argument("--images", type=int, default=24)
    ap.add_argument("--manifest", nargs="+",
                    default=["data/manifests/openfake_core.csv", "data/manifests/openfake_reddit.csv"])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=["production", "mock"], default="production",
                    help="production = 실제 서비스와 같은 Stage 0~5 / mock = 점수만 Mock (예전 방식)")
    args = ap.parse_args()

    k6 = find_k6()
    model = BACKEND / "models" / "detector.onnx"
    if not model.exists():
        sys.exit(f"모델이 없습니다: {model}")

    work = Path(tempfile.mkdtemp(prefix="loadtest_"))
    img_dir = work / "images"
    img_dir.mkdir()
    names = pick_images(args.manifest, args.images, args.seed, img_dir)
    sizes = [(img_dir / n).stat().st_size / 1e6 for n in names]
    print(f"시험 사진 {len(names)}장 (파일 {min(sizes):.1f}~{max(sizes):.1f}MB)")

    db = work / "loadtest.db"
    env = {**os.environ, "USE_MOCK_PIPELINE": "true" if args.mode == "mock" else "false", "MOCK_STAGE3": "true",
           "CACHE_MATCH": "off", "RATE_LIMIT_PER_MIN": "0", "ACCESS_KEY": "",
           "DATABASE_URL": f"sqlite:///{db.as_posix()}", "PYTHONUTF8": "1"}
    # 동시 분석 수 제한: 서버와 같은 방법(.env → 환경 변수 순)으로 읽어 기록만 함
    sys.path.insert(0, str(BACKEND))
    from app.core.config import Settings

    max_concurrent = Settings().MAX_CONCURRENT_ANALYSES
    url = f"http://127.0.0.1:{args.port}"
    log = open(work / "server.log", "w", encoding="utf-8")
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
                               "--port", str(args.port)], cwd=BACKEND, env=env, stdout=log, stderr=subprocess.STDOUT)
    rows = []
    try:
        health = wait_ready(url)
        if not health.get("stages", {}).get("dl"):
            raise RuntimeError(f"딥러닝 모델이 안 불러와짐: {health}")
        if health.get("mode") != args.mode:
            raise RuntimeError(f"서버 모드가 다름: {health.get('mode')} (원하는 모드 {args.mode})")
        idle = server_mem(server.pid)
        print(f"서버 준비 (대기 메모리 {idle:.0f}MB)\n")

        for vus in [int(v) for v in args.vus.split(",")]:
            summary = work / f"summary_{vus}.json"
            sampler = Sampler(server.pid)
            sampler.start()
            subprocess.run([k6, "run", "--quiet", "--summary-export", str(summary),
                            "-e", f"BASE_URL={url}", "-e", f"IMG_DIR={img_dir.as_posix()}",
                            "-e", f"VUS={vus}", "-e", f"DURATION={args.duration}", str(HERE / "analyze.js")],
                           check=False, stdout=subprocess.DEVNULL)
            sampler.stop_flag.set()
            sampler.join()
            m = json.loads(summary.read_text(encoding="utf-8"))["metrics"]
            d = m["http_req_duration"]
            row = {
                "time": datetime.now().isoformat(timespec="seconds"), "label": args.label,
                "cpu": platform.processor() or platform.machine(), "logical_cores": psutil.cpu_count(),
                "model_file": f"{model.name} ({model.stat().st_size / 1e6:.0f}MB)", "vus": vus,
                "duration": args.duration, "images": len(names), "reqs": int(m["http_reqs"]["count"]),
                "rps": round(m["http_reqs"]["rate"], 2), "ok_rate": round(m["checks"]["value"], 3),
                "med_ms": round(d["med"]), "p95_ms": round(d["p(95)"]), "max_ms": round(d["max"]),
                "server_mem_peak_mb": round(sampler.peak), "server_mem_idle_mb": round(idle),
                "server_cpu_avg": round(sum(sampler.cpu) / max(1, len(sampler.cpu)), 1),
                "mode": args.mode, "max_concurrent": max_concurrent,
            }
            rows.append(row)
            print(f"동시 {vus:>2}명 │ 처리 {row['reqs']:>4}건 ({row['rps']:.2f}건/초) │ 성공 {row['ok_rate'] * 100:.0f}% │ "
                  f"응답 중간 {row['med_ms'] / 1000:.1f}s · p95 {row['p95_ms'] / 1000:.1f}s · 최대 {row['max_ms'] / 1000:.1f}s │ "
                  f"서버 메모리 최대 {row['server_mem_peak_mb']}MB │ CPU {row['server_cpu_avg']}%")
    finally:
        server.terminate()
        try:
            server.wait(10)
        except subprocess.TimeoutExpired:
            server.kill()
        log.close()
        # 이번 시험이 만든 결과 이미지만 지움 (임시 DB 에 기록된 분석 id 기준)
        removed = 0
        if db.exists():
            with sqlite3.connect(db) as con:
                ids = [r[0] for r in con.execute("select id from analyses")]
            for i in ids:
                for f in RESULTS_DIR.glob(f"{i}_*"):
                    f.unlink(missing_ok=True)
                    removed += 1
        print(f"\n정리: 결과 이미지 {removed}개 삭제, 임시 폴더 {work}")

    if rows:
        out = HERE / "results" / f"{args.label}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        new = not out.exists()
        with open(out, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerows(rows)
        print(f"저장: {out.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
