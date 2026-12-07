# ONNX 모델 서빙 성능 측정 — 파일 크기 · 불러오기 시간 · 메모리 · 한 장 처리 시간 (CPU)
# 1. 모델 × 스레드 수 조합마다 새 프로세스를 띄워서 잼 (메모리가 서로 섞이지 않게)
# 2. backend stage3 와 같은 방식: CPUExecutionProvider, 입력 (1, 3, 224, 224) 한 장씩
#    입력은 무작위 값. CNN·ViT 는 계산량이 입력 값과 무관해서 실제 사진과 속도가 같음
# 3. 스레드 수를 바꿔 재는 이유: 클라우드 VM 은 vCPU 2~4 개라서, 내 PC(16 스레드) 숫자를 그대로 믿으면 안 됨
#    스레드 1·2·4 결과가 "그 크기 VM 에서의 대략적인 속도"
# 4. 필요한 패키지는 onnxruntime, numpy 뿐 (backend venv 로 서버에서도 그대로 실행 가능)
# 5. 결과는 화면에 표 + results/<라벨>.csv 로 저장 → README 에 정리
#
# 사용 예:
#   python infra/benchmark/bench_onnx.py --label my-pc \
#     --model convnext=ml/artifacts/exp003_jpeg96/detector.onnx \
#     --model clip=ml/artifacts/bench_clip_vitl14/detector.onnx
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
MB = 1024 * 1024


# 현재 프로세스 메모리 (현재 사용량, 최대 사용량) — MB
# 1. Windows: GetProcessMemoryInfo 의 WorkingSet / PeakWorkingSet
# 2. Linux: /proc/self/status 의 VmRSS / VmHWM
# 3. 그 밖의 OS: (0, 0)
def mem_mb() -> tuple[float, float]:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        psapi = ctypes.WinDLL("psapi")
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return pmc.WorkingSetSize / MB, pmc.PeakWorkingSetSize / MB
    try:
        status = Path("/proc/self/status").read_text()
    except OSError:
        return 0.0, 0.0
    vals = {line.split(":")[0]: int(line.split()[1]) for line in status.splitlines() if line.startswith(("VmRSS", "VmHWM"))}
    return vals.get("VmRSS", 0) / 1024, vals.get("VmHWM", 0) / 1024


# 측정 1회 (자식 프로세스에서 실행) → JSON 한 줄 출력
# 1. 불러오기 전 메모리 → 세션 만들기(시간 측정) → 예열 → runs 번 추론 시간 기록
# 2. "모델 메모리" = 최대 메모리 − 불러오기 전 메모리 (파이썬·numpy 기본 사용량 제외)
def worker(model_path: str, threads: int, runs: int, warmup: int) -> None:
    import numpy as np
    import onnxruntime as ort

    base, _ = mem_mb()
    opts = ort.SessionOptions()
    if threads > 0:
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
    t0 = time.perf_counter()
    sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
    load_s = time.perf_counter() - t0
    after_load, _ = mem_mb()

    x = np.random.default_rng(0).standard_normal((1, 3, 224, 224)).astype(np.float32)
    feed = {sess.get_inputs()[0].name: x}
    for _ in range(warmup):
        sess.run(None, feed)
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        sess.run(None, feed)
        times.append((time.perf_counter() - t) * 1000)
    _, peak = mem_mb()

    times.sort()
    pct = lambda q: times[min(len(times) - 1, int(round(q * (len(times) - 1))))]  # noqa: E731
    print(json.dumps({
        "load_s": round(load_s, 2),
        "mem_load_mb": round(after_load - base, 1),
        "mem_peak_mb": round(peak - base, 1),
        "ms_mean": round(sum(times) / len(times), 1),
        "ms_p50": round(pct(0.50), 1),
        "ms_p95": round(pct(0.95), 1),
        "ort": ort.__version__,
    }))


# 측정한 PC 정보 (결과 표에 같이 남김)
def machine_info() -> dict[str, str]:
    cpu = platform.processor()
    if sys.platform.startswith("linux"):
        try:
            cpu = next(l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name"))
        except (OSError, StopIteration):
            pass
    elif sys.platform == "win32":
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True, timeout=20).stdout.strip()
            cpu = out or cpu
        except (OSError, subprocess.SubprocessError):
            pass
    return {"cpu": cpu, "logical_cores": str(os.cpu_count()), "os": f"{platform.system()} {platform.release()}"}


# 모델 × 스레드 수 조합마다 새 프로세스로 측정 → 결과 CSV 에 추가
def main() -> None:
    ap = argparse.ArgumentParser(description="ONNX 서빙 성능 측정 (CPU)")
    ap.add_argument("--model", action="append", required=True, help="이름=경로 (여러 번)")
    ap.add_argument("--threads", default="0,4,2,1", help="쉼표로 구분. 0 = onnxruntime 기본(코어 전부)")
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--label", default=platform.node() or "pc", help="결과 파일 이름 (예: my-pc, azure-b2s)")
    args = ap.parse_args()

    info = machine_info()
    print(f"측정 PC: {info['cpu']} · 논리 코어 {info['logical_cores']} · {info['os']}\n")
    rows = []
    for spec in args.model:
        name, _, path = spec.partition("=")
        p = Path(path).resolve()
        if not p.is_file():
            sys.exit(f"모델 파일이 없습니다: {path}")
        size_mb = round(p.stat().st_size / 1e6, 1)  # 06_export_onnx.py 출력과 같은 단위
        for th in (int(t) for t in args.threads.split(",")):
            cmd = [sys.executable, str(Path(__file__).resolve()), "--_worker", str(p), str(th), str(args.runs), str(args.warmup)]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                sys.exit(f"측정 실패 ({name}, 스레드 {th}):\n{res.stderr[-2000:]}")
            r = json.loads(res.stdout.strip().splitlines()[-1])
            row = {"time": datetime.now().isoformat(timespec="seconds"), "label": args.label, **info,
                   "model": name, "file_mb": size_mb, "threads": th or "auto", **r}
            rows.append(row)
            print(f"{name:10s} 스레드 {str(row['threads']):>4s} │ 파일 {size_mb:7.1f} MB │ 불러오기 {r['load_s']:5.2f}s │ "
                  f"메모리 {r['mem_peak_mb']:7.1f} MB │ 한 장 p50 {r['ms_p50']:7.1f} ms · p95 {r['ms_p95']:7.1f} ms")

    out = HERE / "results" / f"{args.label}.csv"
    out.parent.mkdir(exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"\n✅ 저장: {out.relative_to(HERE.parents[1]).as_posix()}")


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "--_worker":
        worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
    else:
        main()
