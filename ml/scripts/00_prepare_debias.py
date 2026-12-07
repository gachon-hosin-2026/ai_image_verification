# 편향 제거 데이터 준비 (exp004·exp005·exp006) — Synthbuster + RAISE + Tiny-GenImage (+ 직접 찍은 사진), 크기·압축 편향 제거
#
# 배경: exp000~002 는 Tiny-GenImage(실사 = 작은 JPEG 웹 사진, AI = 큰 PNG)로 학습해서
#       모델이 생성 흔적 대신 "크기·JPEG 압축"으로 구분하는 지름길을 배움 (논문 "Fake or JPEG?" 2024 과 같은 문제)
# 해결: ① 실사에 카메라 원본(RAISE)을 섞고 ② AI 에 최신 상용 생성기(Synthbuster)를 섞고
#       ③ 실사·AI 모두에 "똑같은" 무작위 축소 + 무작위 JPEG 압축을 적용 → 크기·압축으로는 구분 불가능하게 만듦
#
# 하위 명령
#   synthbuster : Zenodo 에서 synthbuster.zip(12.4GB) 받기 → 풀기 → 생성기 폴더 찾기 → sb_index.json
#   raise       : RAISE-1k CSV 의 NEF 주소로 원본 받기 → 일반 사진(RGB)으로 변환 → 긴 변 2048 PNG 로 저장
#   tiny        : Hugging Face Tiny-GenImage 에서 실사·생성기별 원본 저장
#   build       : 위 재료에서 골라 편향 제거 처리 → ml/data/raw/ 에 저장 + ml/data/manifests/base.csv 작성
#   add-real    : 직접 찍은 사진 등 실사 폴더를 같은 편향 제거로 처리해 기존 base.csv 에 추가 (exp005: 내 폰 사진)
#
# 실행 순서 (Colab 기준, GPU 는 04 부터 필요)
#   python scripts/00_prepare_debias.py synthbuster                     # 12.4GB, aria2c 로 받으면 빠름
#   python scripts/00_prepare_debias.py raise --csv RAISE_1k.csv --max 500   # CSV 는 RAISE 사이트에서 직접 신청
#   python scripts/00_prepare_debias.py tiny --per-gen 500
#   python scripts/00_prepare_debias.py build --clean                   # → data/manifests/base.csv (exp004)
#   python scripts/00_prepare_debias.py add-real --src 내사진폴더 --source phone   # (exp005)
#   python scripts/02_normalize.py --manifest data/manifests/base.csv --size 256  # 이후 03 → 04 → 05 → 06 는 기존과 같음
#
#   exp006 (사진을 덜 줄이기): 짧은 변 448~512 로만 줄이고, 그보다 작은 원본은 뺌 → 02 는 --size 448
#   python scripts/00_prepare_debias.py build --clean --per-gen 300 --short-min 448 --short-max 512 --min-short 448 --reserve-real 900
#   python scripts/00_prepare_debias.py add-real --src 내사진폴더 --source phone --short-min 448 --short-max 512 --min-short 448
#   → 04 는 input_mode: crop5 (448 영역의 224 조각 5개 중 하나로 학습, 서버·평가는 5개 평균)
#
# 데이터 출처·라이선스 (모두 비상업 연구·교육용, 이미지는 Git 에 올리지 않음)
#   - Synthbuster: Zenodo 10066460, CC BY-NC-SA 4.0
#   - RAISE-1k: http://loki.disi.unitn.it/RAISE/ (신청서 + 약관 동의, 논문 인용 필요: Dang-Nguyen et al., ACM MMSys 2015)
#   - Tiny-GenImage: Hugging Face TheKernel01/Tiny-GenImage, CC BY-NC-SA 4.0
#
# 서버(Stage 3) 추론 규칙과 짝 (exp004·005): 짧은 변을 288 로 줄임(작으면 그대로) → 가운데 256 → 224
#   (exp006: 짧은 변 480 → 가운데 448 → 224 조각 5개의 실사 확률 평균, backbones.five_crops)
# 학습 때 짧은 변을 [256, 320] 에서 무작위로 줄이므로 288 은 학습 범위 한가운데
# - 범위를 좁게 잡은 이유: 실사 대부분(ImageNet)은 원래 짧은 변 ~375 라 더 키울 수 없음 → 범위가 넓으면 "크면 AI" 꼼수가 생김
# - 원래 256px 인 생성기(ADM·VQDM·GLIDE)는 뺌: 축소를 한 번도 안 거쳐서 "축소 흔적 없으면 AI" 꼼수가 생김
# - 덤: 큰 사진도 288 로 줄여 가운데 256 을 보므로 사진 대부분(짧은 변의 89%)을 보고 판단함
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import re
import shutil
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
try:  # 아이폰 HEIC 사진 읽기
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
RAISE_ID = re.compile(r"r[0-9a-f]{8}t", re.I)
SB_URL = "https://zenodo.org/records/10066460/files/synthbuster.zip?download=1"
TINY_REPO = "TheKernel01/Tiny-GenImage"
ML_DIR = Path(__file__).resolve().parents[1]  # ml/ 폴더


# 비교용 이름 (소문자 + 영문·숫자만)
def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


# 바로 출력 (Colab 에서 늦게 보이지 않게)
def log(msg: str) -> None:
    print(msg, flush=True)


# ── Synthbuster ─────────────────────────────────────────────────────

# 폴더 이름 → 생성기 이름 (폴더 이름 표기가 조금 달라도 맞추도록 글자만 비교)
def sb_generator(folder_name: str) -> str | None:
    n = norm(folder_name)
    if "dalle2" in n or n == "dalle2":
        return "dalle2"
    if "dalle3" in n:
        return "dalle3"
    if "firefly" in n:
        return "firefly"
    if "midjourney" in n or n.startswith("mj"):
        return "midjourney_v5"
    if "glide" in n:
        return "glide"
    if "stablediffusion" in n or n.startswith("sd"):
        if "xl" in n:
            return "sdxl"
        d = n.replace("stablediffusion", "").replace("sd", "")
        if d.startswith("13"):
            return "sd13"
        if d.startswith("14"):
            return "sd14"
        if d.startswith("2"):
            return "sd2"
    return None


# 큰 파일 받기 (.part 로 받다가 다 받으면 이름 바꿈, 1GB 마다 진행 상황 출력)
def download(url: str, dst: Path, chunk: int = 8 << 20) -> None:
    import requests

    tmp = dst.with_suffix(dst.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done, next_report, t0 = 0, 1 << 30, time.time()
        with open(tmp, "wb") as f:
            for part in r.iter_content(chunk):
                f.write(part)
                done += len(part)
                if done >= next_report:
                    speed = done / max(time.time() - t0, 1e-6) / 1e6
                    log(f"  {done / 1e9:.1f} / {total / 1e9:.1f} GB  ({speed:.0f} MB/s)")
                    next_report += 1 << 30
    tmp.rename(dst)


# synthbuster 명령: 받기 → 풀기 → 생성기 폴더 찾기 → sb_index.json
def cmd_synthbuster(a) -> None:
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    root = work / "extracted"
    if not root.exists() or not any(root.rglob("*.png")) and not any(root.rglob("*.jpg")):
        z = work / "synthbuster.zip"
        if not z.exists():
            log(f"⬇️ Synthbuster 다운로드 시작 (12.4GB, 몇 분~수십 분): {a.url}")
            download(a.url, z)
        log("📦 압축 푸는 중...")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(root)
        if not a.keep_zip:
            z.unlink()

    groups: dict[str, list[str]] = defaultdict(list)
    unknown = Counter()
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() in EXTS and not p.name.startswith("."):
            g = sb_generator(p.parent.name)
            if g:
                groups[g].append(str(p))
            else:
                unknown[str(p.parent.relative_to(root))] += 1

    log("\n생성기 폴더 매핑 결과:")
    for g in sorted(groups):
        first = groups[g][0]
        with Image.open(first) as im:
            info = f"{im.format} {im.size[0]}x{im.size[1]}"
        paired = sum(bool(RAISE_ID.search(Path(p).stem)) for p in groups[g])
        log(f"  {g:<14} {len(groups[g]):>5}장  예: {Path(first).parent.name}/{Path(first).name} ({info})  RAISE 짝 이름 {paired}장")
    if unknown:
        log(f"⚠️ 생성기를 알 수 없는 폴더 (사용 안 함): {dict(unknown)}")
    (work / "sb_index.json").write_text(json.dumps(groups, ensure_ascii=False))
    log(f"\n✅ 목록 저장: {work / 'sb_index.json'}")


# ── RAISE ───────────────────────────────────────────────────────────

# RAISE CSV → (사진 ID, 원본 주소) 목록
def _raise_rows(csv_path: Path) -> list[tuple[str, str]]:
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("CSV 가 비어 있습니다.")
    cols = {c.strip().lower(): c for c in rows[0].keys()}
    url_col = cols.get("nef") or cols.get("tiff") or cols.get("tif")
    id_col = cols.get("file")
    if not url_col:
        sys.exit(f"CSV 에 NEF/TIFF 주소 열이 없습니다. 열: {list(rows[0].keys())}")
    out = []
    for r in rows:
        url = (r.get(url_col) or "").strip()
        if not url:
            continue
        rid = (r.get(id_col) or "").strip() if id_col else ""
        m = RAISE_ID.search(rid) or RAISE_ID.search(url)
        out.append((m.group(0).lower() if m else Path(url).stem, url))
    return out


# RAW(NEF 등)·일반 이미지 → RGB 이미지
def _decode(path: Path) -> Image.Image:
    if path.suffix.lower() in {".nef", ".dng", ".cr2", ".arw"}:
        import rawpy

        with rawpy.imread(str(path)) as raw:
            rgb = raw.postprocess(use_camera_wb=True, output_bps=8)
        return Image.fromarray(rgb)
    import cv2

    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED | cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if arr is None:
        return Image.open(path).convert("RGB")
    if arr.dtype != np.uint8:
        arr = (arr.astype(np.float32) / np.iinfo(arr.dtype).max * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


# RAISE 사진 1장 받기 → 변환 → 긴 변 max_side PNG 로 저장 (실패하면 다시 시도)
def _fetch_one(rid: str, url: str, out_dir: Path, max_side: int, retries: int = 3) -> str:
    import requests

    dst = out_dir / f"{rid}.png"
    if dst.exists():
        return "skip"
    tmp = out_dir / "_tmp" / f"{rid}{Path(url.split('?')[0]).suffix or '.nef'}"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for part in r.iter_content(4 << 20):
                        f.write(part)
            img = _decode(tmp).convert("RGB")
            w, h = img.size
            s = max_side / max(w, h)
            if s < 1:
                img = img.resize((round(w * s), round(h * s)), Image.LANCZOS)
            img.save(dst, "PNG")
            return "ok"
        except Exception as e:  # 서버가 잠깐 끊기는 경우가 있어 다시 시도
            err = e
            time.sleep(3 * (attempt + 1))
        finally:
            tmp.unlink(missing_ok=True)
    return f"fail: {err}"


# raise 명령: RAISE 원본 여러 장을 동시에 받기
def cmd_raise(a) -> None:
    rows = _raise_rows(Path(a.csv))
    random.Random(a.seed).shuffle(rows)
    rows = rows[: a.max] if a.max > 0 else rows
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log(f"⬇️ RAISE {len(rows)}장 받기 (동시 {a.workers}개, 이미 받은 건 건너뜀) → {out}")
    stats, t0 = Counter(), time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(_fetch_one, rid, url, out, a.max_side): rid for rid, url in rows}
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            stats["fail" if res.startswith("fail") else res] += 1
            if res.startswith("fail") and stats["fail"] <= 5:
                log(f"  ⚠️ {futs[fut]}: {res}")
            if i % 25 == 0 or i == len(rows):
                el = time.time() - t0
                log(f"  {i}/{len(rows)}  (완료 {stats['ok'] + stats['skip']}, 실패 {stats['fail']}, {el / 60:.1f}분 경과, 남은 예상 {el / i * (len(rows) - i) / 60:.0f}분)")
    shutil.rmtree(out / "_tmp", ignore_errors=True)
    n = len(list(out.glob("*.png")))
    log(f"✅ RAISE 사용 가능 {n}장 ({out})")


# ── Tiny-GenImage ───────────────────────────────────────────────────

# 파일 앞부분으로 확장자 추측 (모르면 .png)
def _ext(b: bytes) -> str:
    if b[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return ".webp"
    return ".png"


# tiny 명령: Tiny-GenImage 에서 실사·생성기별 원본 저장
def cmd_tiny(a) -> None:
    from datasets import Image as HFImage, concatenate_datasets, load_dataset

    dd = load_dataset(a.repo)
    parts = [d.add_column("hf_split", [k] * len(d)) for k, d in dd.items()]
    ds = (concatenate_datasets(parts) if len(parts) > 1 else parts[0]).cast_column("image", HFImage(decode=False))
    names = list(ds.features["generator"].names)
    gens = ds["generator"]
    counts = Counter(gens)
    log("Tiny-GenImage 구성: " + ", ".join(f"{n} {counts.get(i, 0)}" for i, n in enumerate(names)))
    by_norm = {norm(n): i for i, n in enumerate(names)}
    real_id = next(i for i, n in enumerate(names) if norm(n) in ("real", "nature", "imagenet"))

    plan = [("real", real_id, a.real)] + [(norm(g), by_norm[norm(g)], a.per_gen) for g in a.gens]
    out = Path(a.out)
    for folder, gid, n in plan:
        idx = [k for k, g in enumerate(gens) if g == gid]
        random.Random(a.seed).shuffle(idx)
        idx = sorted(idx[:n])
        d = out / folder
        d.mkdir(parents=True, exist_ok=True)
        for k, ex in zip(idx, ds.select(idx)):
            b = ex["image"]["bytes"]
            (d / f"{ex['hf_split']}_{k:06d}{_ext(b)}").write_bytes(b)
        log(f"✅ tiny/{folder:<12} {len(idx):>5}장")


# ── build: 편향 제거 + manifest ─────────────────────────────────────

# 실사·AI 공통 처리 (같은 함수, 같은 확률)
# 1. 짧은 변 목표값 t 를 [short_min, short_max] 에서 뽑아, 이미지가 더 크면 t 로 축소 (확대는 안 함)
# 2. jpeg_prob 확률로 JPEG(품질 q_min~q_max) 저장, 나머지는 PNG
# 3. 이미지마다 경로로 시드를 정해서 다시 실행해도 같은 결과
# 4. (exp011) JPEG 이력 맞추기: 원본이 손실 압축이 아닌 이미지(AI 의 PNG, RAISE)는 pre_jpeg_prob 확률로
#    "예전에 한 번 JPEG 로 저장됐던 흔적" 을 먼저 만듦 → 크기 t×m (m 은 1 ~ pre_scale_max, 로그 균등) 에서 JPEG 저장 후 t 로 축소
#    이유: 실사(ImageNet 웹 JPEG, 폰 JPEG·HEIC)는 원래 손실 압축 이력이 있고 AI(PNG)는 없어서,
#    축소·재압축 뒤에도 남는 희미한 이력을 "실사 단서" 로 배움 (exp010 이 JPEG 로 저장한 AI 이미지를 실사로 판정한 원인)
LOSSY = {"JPEG", "MPO", "HEIF", "HEIC", "AVIF"}  # 원래 손실 압축으로 저장된 형식 (MPO = 갤럭시·아이폰의 여러 장 JPEG)


# 편향 제거 처리 1장
# 1. 무작위 크기로 축소 → 확률에 따라 JPEG(무작위 품질) 또는 PNG 로 저장
# 2. 같은 사진은 항상 같은 결과 (시드 + 이름으로 난수 고정)
def debias(img: Image.Image, key: str, a, lossy_src: bool = False) -> tuple[bytes, str, dict]:
    rng = np.random.default_rng(int(hashlib.sha256(f"{a.seed}:{key}".encode()).hexdigest()[:12], 16))
    img = img.convert("RGB")
    w, h = img.size
    t = int(rng.integers(a.short_min, a.short_max + 1))
    hist = 1 if lossy_src else 0
    pre_p = getattr(a, "pre_jpeg_prob", 0.0)
    if pre_p > 0 and not lossy_src and rng.random() < pre_p:
        m = float(np.exp(rng.uniform(0.0, np.log(max(1.0, a.pre_scale_max)))))
        mid = t * m
        if min(w, h) > mid:
            s = mid / min(w, h)
            img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
        b = io.BytesIO()
        img.save(b, "JPEG", quality=int(rng.integers(a.pre_q_min, a.pre_q_max + 1)))
        img = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
        w, h = img.size
        hist = 1
    if min(w, h) > t:
        s = t / min(w, h)
        img = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    buf = io.BytesIO()
    if rng.random() < a.jpeg_prob:
        q = int(rng.integers(a.q_min, a.q_max + 1))
        img.save(buf, "JPEG", quality=q)
        return buf.getvalue(), ".jpg", {"short": min(img.size), "q": q, "hist": hist}
    img.save(buf, "PNG")
    return buf.getvalue(), ".png", {"short": min(img.size), "q": 0, "hist": hist}


# 같은 원본에서 나온 사진 묶음 ID (학습·검증에 나눠 들어가지 않게)
def _group_id(source: str, stem: str) -> str:
    m = RAISE_ID.search(stem)
    return f"raise-{m.group(0).lower()}" if m else f"{source}-{stem}"


# 정렬 후 시드로 섞어서 n 장 고름 (n 0 이면 전부)
def _pick(paths: list[str], n: int, seed: int) -> list[str]:
    paths = sorted(paths)
    random.Random(seed).shuffle(paths)
    return sorted(paths[:n]) if n > 0 else sorted(paths)


# 폴더 안 이미지 파일 목록 (폴더가 없으면 빈 목록)
def _list(folder: Path) -> list[str]:
    return [str(p) for p in sorted(folder.glob("*")) if p.suffix.lower() in EXTS] if folder.exists() else []


# 짧은 변이 min_short 이상인 이미지만 남김 (exp006: 작은 이미지는 축소를 못 거쳐 "축소 흔적 없음" 꼼수가 생기므로 뺌)
def _big(paths: list[str], min_short: int, label: str = "") -> list[str]:
    if min_short <= 0 or not paths:
        return paths
    keep = []
    for p in paths:
        try:
            with Image.open(p) as im:
                if min(im.size) >= min_short:
                    keep.append(p)
        except Exception:
            pass
    log(f"  크기 필터 {label}: {len(keep)}/{len(paths)}장 (짧은 변 ≥ {min_short})")
    return keep


# build 명령: 재료에서 골라 편향 제거 → data/raw/ 저장 + base.csv 작성
def cmd_build(a) -> None:
    ml = Path(a.ml_dir).resolve()
    sys.path.insert(0, str(ml))
    from common import LABEL_AI, LABEL_REAL, SPLIT_UNSEEN, assign_split, rel, write_manifest

    sb = json.loads(Path(a.sb_index).read_text()) if a.sb_index and Path(a.sb_index).exists() else {}
    tiny = Path(a.tiny_dir) if a.tiny_dir else None
    items: list[tuple[str, int, str, str, bool]] = []   # (원본 경로, 라벨, 출처, 생성기, 세트 D 여부)

    def add_ai(source: str, gen: str, paths: list[str], unseen: bool) -> int:
        sel = _pick(_big(paths, a.min_short, f"{source}/{gen}"), a.per_gen, a.seed)
        items.extend((p, LABEL_AI, source, gen, unseen) for p in sel)
        if not sel:
            log(f"⚠️ {source}/{gen}: 이미지가 없습니다")
        return len(sel)

    n_train_ai = 0
    for g in a.sb_train:
        n_train_ai += add_ai("synthbuster", g, sb.get(g, []), False)
    for g in a.sb_unseen:
        add_ai("synthbuster", g, sb.get(g, []), True)
    for g in a.tiny_train:
        n_train_ai += add_ai("tiny", norm(g), _list(tiny / norm(g)) if tiny else [], False)
    for g in a.tiny_unseen:
        add_ai("tiny", norm(g), _list(tiny / norm(g)) if tiny else [], True)

    # 실사: RAISE 전부 + 모자란 만큼 ImageNet(Tiny 실사) → 학습용 AI 수와 맞춤
    raise_paths = _big(_list(Path(a.raise_dir)) if a.raise_dir else [], a.min_short, "raise")
    raise_sel = _pick(raise_paths, min(len(raise_paths), n_train_ai), a.seed)
    need = max(0, n_train_ai - len(raise_sel) - a.reserve_real)  # reserve_real: 나중에 add-real 로 넣을 실사 몫 (예: 폰 사진)
    imnet = _pick(_big(_list(tiny / "real") if tiny else [], a.min_short, "imagenet"), need, a.seed) if need else []
    items.extend((p, LABEL_REAL, "raise", "real-raise", False) for p in raise_sel)
    items.extend((p, LABEL_REAL, "imagenet", "real-imagenet", False) for p in imnet)
    if len(raise_sel) + len(imnet) + a.reserve_real < n_train_ai:
        log(f"⚠️ 실사가 부족합니다: 실사 {len(raise_sel) + len(imnet)} (+ 추가 예정 {a.reserve_real}) < 학습 AI {n_train_ai}")

    out_root = ml / "data" / "raw"
    if out_root.exists() and a.clean:
        shutil.rmtree(out_root)

    def work(item):
        src, label, source, gen, unseen = item
        stem = Path(src).stem
        kind = "unseen" if unseen else ("real" if label == LABEL_REAL else "ai")
        with Image.open(src) as im:
            data, ext, info = debias(im, f"{source}/{gen}/{stem}", a, lossy_src=im.format in LOSSY)
        dst = out_root / kind / f"{source}_{gen}" / f"{stem}{ext}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        gid = _group_id(source, stem)
        split = SPLIT_UNSEEN if unseen else assign_split(gid, seed=a.seed)
        row = {"path": rel(dst), "label": label, "source": source, "generator": gen,
               "group_id": gid, "split": split, "variant": "orig"}
        return row, info

    rows, infos, t0 = [], [], time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (row, info) in enumerate(ex.map(work, items), 1):
            rows.append(row)
            infos.append((row["label"], info))
            if i % 1000 == 0:
                log(f"  {i}/{len(items)} 처리 ({(time.time() - t0) / 60:.1f}분)")

    write_manifest(rows, ml / a.out)
    c = Counter((r["split"], "real" if int(r["label"]) == LABEL_REAL else "ai") for r in rows)
    log(f"\n✅ {len(rows)}장 → {a.out}")
    for s in "ABCD":
        log(f"  세트 {s}: 실사 {c[(s, 'real')]:>6}  AI {c[(s, 'ai')]:>6}")
    log("\n출처별: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(f"{r['source']}/{r['generator']}" for r in rows).items())))

    # 편향 점검: 실사·AI 의 크기·JPEG 비율이 비슷해야 함
    log("\n편향 점검 (실사 vs AI — 비슷해야 정상)")
    for lab, name in ((LABEL_REAL, "실사"), (LABEL_AI, "AI")):
        sh = np.array([i["short"] for l, i in infos if l == lab])
        qs = np.array([i["q"] for l, i in infos if l == lab])
        if len(sh):
            hs = np.array([i.get("hist", 0) for l, i in infos if l == lab])
            log(f"  {name}: 짧은 변 중앙값 {np.median(sh):.0f} (25~75%: {np.percentile(sh, 25):.0f}~{np.percentile(sh, 75):.0f}) · JPEG 비율 {np.mean(qs > 0):.0%} · JPEG 품질 중앙값 {np.median(qs[qs > 0]) if (qs > 0).any() else 0:.0f} · 이전 압축 이력 {np.mean(hs):.0%}")

    summary = {k: v for k, v in vars(a).items() if k != "func"}
    summary.update(n_rows=len(rows), n_train_ai=n_train_ai, n_raise=len(raise_sel), n_imagenet=len(imnet),
                   counts={f"{k[0]}-{k[1]}": v for k, v in c.items()})
    (out_root / "PREPARE_SUMMARY.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))


# 실사 폴더 추가 (exp004: 내 폰 사진)
# 1. 사진마다 EXIF 회전을 바로잡고, 같은 편향 제거(debias)를 copies 번 적용 → 축소 크기·JPEG 품질이 다른 여러 버전
# 2. 같은 사진의 버전들은 group_id 가 같아서 반드시 같은 세트(A/B/C)로 감 → 시험에 새어 들어가지 않음
# 3. 기존 base.csv 에 이어 붙임 (같은 경로는 덮어씀)
def cmd_add_real(a) -> None:
    from PIL import ImageOps

    ml = Path(a.ml_dir).resolve()
    sys.path.insert(0, str(ml))
    from common import LABEL_REAL, assign_split, read_manifest, rel, write_manifest

    src = sorted(p for p in Path(a.src).rglob("*") if p.suffix.lower() in EXTS and not p.name.startswith("."))
    if not src:
        sys.exit(f"사진이 없습니다: {a.src}")
    fmt = Counter(p.suffix.lower() for p in src)
    log(f"📷 {len(src)}장 발견 · 형식 {dict(fmt)}")
    out_dir = ml / "data" / "raw" / "real" / a.source
    out_dir.mkdir(parents=True, exist_ok=True)

    def work(p: Path):
        rows, infos = [], []
        try:
            with Image.open(p) as im:
                lossy = im.format in LOSSY
                im = ImageOps.exif_transpose(im)
                if min(im.size) < a.min_short:
                    log(f"  건너뜀 (작음 {im.size[0]}×{im.size[1]}) {p.name}")
                    return rows, infos
                stem = re.sub(r"[^A-Za-z0-9_-]", "_", p.stem)
                # --group-batch: 카톡 등으로 한 번에 받은 사진(이름_01, 이름_02 ...)은 같은 자리에서 연달아 찍은 경우가 많아
                # 같은 그룹으로 묶음 → 학습·시험 세트에 비슷한 사진이 나뉘어 들어가는 것을 막음
                gid = f"{a.source}-{re.sub(r'_[0-9]{1,3}$', '', stem) if a.group_batch else stem}"
                split = a.force_split or assign_split(gid, seed=a.seed)  # --force-split A: 시험용을 따로 떼어 둔 경우 전부 학습에
                for k in range(a.copies):
                    data, ext, info = debias(im, f"{a.source}/{stem}/{k}", a, lossy_src=lossy)
                    dst = out_dir / f"{stem}_v{k}{ext}"
                    dst.write_bytes(data)
                    rows.append({"path": rel(dst), "label": LABEL_REAL, "source": a.source, "generator": f"real-{a.source}",
                                 "group_id": gid, "split": split, "variant": "orig"})
                    infos.append(info)
        except Exception as e:
            log(f"  ⚠️ 읽기 실패 {p.name}: {e}")
        return rows, infos

    new_rows, infos = [], []
    with ThreadPoolExecutor(a.workers) as ex:
        for r, i in ex.map(work, src):
            new_rows += r
            infos += i
    manifest = ml / a.manifest
    old = [r for r in read_manifest(manifest) if r["source"] != a.source] if manifest.exists() else []
    write_manifest(old + new_rows, manifest)

    photos = Counter((r["split"]) for r in new_rows[:: max(a.copies, 1)])
    log(f"\n✅ {len(src)}장 × {a.copies}버전 = {len(new_rows)}줄 추가 → {a.manifest} (전체 {len(old) + len(new_rows)}줄)")
    log("  사진 수 기준 세트: " + ", ".join(f"{s} {photos[s]}장" for s in "ABC"))
    sh = np.array([i["short"] for i in infos]); qs = np.array([i["q"] for i in infos])
    hs = np.array([i.get("hist", 0) for i in infos])
    log(f"  편향 점검: 짧은 변 중앙값 {np.median(sh):.0f} · JPEG 비율 {np.mean(qs > 0):.0%} · JPEG 품질 중앙값 {np.median(qs[qs > 0]) if (qs > 0).any() else 0:.0f} · 이전 압축 이력 {np.mean(hs):.0%}  (build 의 실사·AI 와 비슷하면 정상)")
    s = json.loads((ml / "data/raw/PREPARE_SUMMARY.json").read_text()) if (ml / "data/raw/PREPARE_SUMMARY.json").exists() else {}
    s.setdefault("added_real", {})[a.source] = {"src": str(a.src), "photos": len(src), "copies": a.copies, "rows": len(new_rows),
                                                "split_photos": dict(photos)}
    (ml / "data/raw/PREPARE_SUMMARY.json").write_text(json.dumps(s, ensure_ascii=False, indent=2))


# 하위 명령 인자 정의 → 고른 명령 실행
def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)

    s = sub.add_parser("synthbuster")
    s.add_argument("--work", default="/content/synthbuster")
    s.add_argument("--url", default=SB_URL)
    s.add_argument("--keep-zip", action="store_true")
    s.set_defaults(func=cmd_synthbuster)

    s = sub.add_parser("raise")
    s.add_argument("--csv", required=True)
    s.add_argument("--out", default="/content/raise_png")
    s.add_argument("--max", type=int, default=500)
    s.add_argument("--max-side", type=int, default=2048)
    s.add_argument("--workers", type=int, default=6)
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_raise)

    s = sub.add_parser("tiny")
    s.add_argument("--out", default="/content/tiny")
    s.add_argument("--repo", default=TINY_REPO)
    s.add_argument("--gens", nargs="+", default=["SD15", "Midjourney", "Wukong"])
    s.add_argument("--per-gen", type=int, default=500)
    s.add_argument("--real", type=int, default=6000)
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_tiny)

    s = sub.add_parser("build")
    s.add_argument("--ml-dir", default=str(ML_DIR))
    s.add_argument("--sb-index", default="/content/synthbuster/sb_index.json")
    s.add_argument("--raise-dir", default="/content/raise_png")
    s.add_argument("--tiny-dir", default="/content/tiny")
    s.add_argument("--sb-train", nargs="*", default=["dalle2", "midjourney_v5", "sd13", "sd14", "sd2", "sdxl"])
    s.add_argument("--sb-unseen", nargs="*", default=["dalle3", "firefly"])
    s.add_argument("--tiny-train", nargs="*", default=["SD15", "Midjourney", "Wukong"])
    s.add_argument("--tiny-unseen", nargs="*", default=[])
    s.add_argument("--per-gen", type=int, default=500)
    s.add_argument("--short-min", type=int, default=256)
    s.add_argument("--short-max", type=int, default=320)
    s.add_argument("--min-short", type=int, default=0, help="짧은 변이 이보다 작은 원본은 뺌 (exp006: 448)")
    s.add_argument("--reserve-real", type=int, default=0, help="add-real 로 나중에 넣을 실사 수 (ImageNet 을 그만큼 덜 채움)")
    s.add_argument("--jpeg-prob", type=float, default=0.8)
    s.add_argument("--q-min", type=int, default=70)
    s.add_argument("--q-max", type=int, default=95)
    s.add_argument("--pre-jpeg-prob", type=float, default=0.0, help="(exp011) 손실 압축 이력이 없는 원본에 이전 JPEG 흔적을 만들 확률")
    s.add_argument("--pre-q-min", type=int, default=75)
    s.add_argument("--pre-q-max", type=int, default=97)
    s.add_argument("--pre-scale-max", type=float, default=6.0, help="이전 JPEG 를 저장할 크기 = 목표 크기 × (1 ~ 이 값)")
    s.add_argument("--out", default="data/manifests/base.csv")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--clean", action="store_true", help="data/raw 를 지우고 다시 만듦")
    s.set_defaults(func=cmd_build)

    s = sub.add_parser("add-real")
    s.add_argument("--ml-dir", default=str(ML_DIR))
    s.add_argument("--src", required=True, help="실사 사진 폴더 (예: 드라이브의 내 폰 사진 폴더)")
    s.add_argument("--source", default="phone")
    s.add_argument("--copies", type=int, default=5, help="사진마다 만들 편향 제거 버전 수")
    s.add_argument("--manifest", default="data/manifests/base.csv")
    s.add_argument("--short-min", type=int, default=256)
    s.add_argument("--short-max", type=int, default=320)
    s.add_argument("--min-short", type=int, default=0, help="짧은 변이 이보다 작은 사진은 뺌")
    s.add_argument("--group-batch", action="store_true", help="이름_01, 이름_02 처럼 끝 번호만 다른 사진을 한 그룹으로 묶음")
    s.add_argument("--force-split", choices=["A", "B", "C"], default=None, help="모든 사진을 이 세트에 넣음 (시험용을 미리 떼어 둔 경우 A)")
    s.add_argument("--jpeg-prob", type=float, default=0.8)
    s.add_argument("--q-min", type=int, default=70)
    s.add_argument("--q-max", type=int, default=95)
    s.add_argument("--pre-jpeg-prob", type=float, default=0.0, help="(exp011) 손실 압축 이력이 없는 원본에 이전 JPEG 흔적을 만들 확률")
    s.add_argument("--pre-q-min", type=int, default=75)
    s.add_argument("--pre-q-max", type=int, default=97)
    s.add_argument("--pre-scale-max", type=float, default=6.0, help="이전 JPEG 를 저장할 크기 = 목표 크기 × (1 ~ 이 값)")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_add_real)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
