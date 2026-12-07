# 4단계 — 백본 피처 추출 (한 번만 뽑아서 저장)
# 1. 백본은 동결이라 같은 이미지는 항상 같은 피처가 나옴. 그래서 한 번만 뽑아 두면 헤드 학습은 몇 초면 끝남
# 2. 저장 위치는 백본·입력 방식별로 공유 (artifacts/features/<백본>__<입력방식>.npz)
#    → 같은 백본을 쓰는 다른 실험은 다시 뽑지 않고 재사용
# 3. 이미 뽑은 이미지는 건너뛰고 새 이미지만 추가로 뽑음
#
# 사용 예:
#   python scripts/04_extract_features.py --config configs/exp000_baseline.yaml
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backbones import build_backbone, load_image, normalize  # noqa: E402
from common import (  # noqa: E402
    feature_cache_path, load_config, load_feature_cache, read_manifest, rel, resolve, set_seed,
)


# 백본으로 이미지 특징을 뽑아 캐시 파일(.npz)에 저장
def main() -> None:
    ap = argparse.ArgumentParser(description="백본 피처 추출")
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")

    rows = read_manifest(resolve(cfg["manifest"]))
    if cfg.get("eval_manifest"):  # 평가를 다른 데이터로 할 때는 그 이미지 피처도 같이 뽑음
        rows += read_manifest(resolve(cfg["eval_manifest"]))
    cache_path = feature_cache_path(cfg)
    cache = load_feature_cache(cache_path)
    todo = sorted({r["path"] for r in rows} - set(cache))
    print(f"피처 캐시: {rel(cache_path)} (이미 {len(cache)}장, 새로 {len(todo)}장)")
    if not todo:
        print("✅ 새로 뽑을 이미지가 없습니다.")
        return

    model, dim, mean, std = build_backbone(cfg)
    model.to(device)
    size, mode, bs = cfg.get("image_size", 224), cfg.get("input_mode", "resize"), cfg.get("batch_size", 32)
    print(f"백본 {cfg['backbone']} ({dim}차원) · 입력 {mode} {size} · 장치 {device}")

    with torch.inference_mode():
        for i in tqdm(range(0, len(todo), bs), desc="features"):
            batch_paths = todo[i : i + bs]
            x = torch.stack([load_image(resolve(p), size, mode, cfg.get("crop_region", 448)) for p in batch_paths])
            x = normalize(x, mean, std).to(device)
            f = model(x).float().cpu().numpy()
            for p, v in zip(batch_paths, f):
                cache[p] = v

    paths = np.array(sorted(cache))
    feats = np.stack([cache[p] for p in paths]).astype(np.float32)
    np.savez_compressed(cache_path, paths=paths, feats=feats)
    print(f"✅ 저장: {rel(cache_path)} ({len(paths)}장 × {feats.shape[1]}차원)")


if __name__ == "__main__":
    main()
