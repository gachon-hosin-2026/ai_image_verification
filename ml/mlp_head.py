# 비선형 판단층 (MLP) — exp018
# 배경: 로지스틱 회귀(직선 하나)는 70종이 넘는 생성기를 한 번에 가르기엔 부족함 (exp014a: C 84%)
#       → 고정된 CLIP 특징 위에 작은 신경망(2층)을 올림. 백본은 그대로 고정 (특징 캐시 재사용, 학습 몇 분)
# 구조: 표준화(학습 데이터 평균·표준편차) → Linear(특징 → hidden) → GELU → Dropout → Linear(hidden → 1) = 실사 logit
# 학습: AdamW, 실사·AI 균형 가중치(class_weight balanced 와 같은 식) × 원본 가중치, 교차 엔트로피
# 저장: artifacts/<이름>/mlp.pt (가중치 + 표준화 값 + 설정) → 06b_export_fusion.py 가 서버용 ONNX 에 넣음
#       조각별 특징 (N, h, w, 차원) 에도 그대로 적용됨 (마지막 차원에만 작동) → 히트맵 유지
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


# 판단층 MLP: 표준화(평균·표준편차 버퍼) → Linear → GELU → Dropout → Linear(실사 logit)
class MLPHead(torch.nn.Module):
    # dim = 입력 특징 길이 (CLIP 중간층 4864), hidden = 가운데 층 크기
    def __init__(self, dim: int, hidden: int = 1024, dropout: float = 0.3):
        super().__init__()
        self.dim, self.hidden, self.dropout = dim, hidden, dropout
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("sd", torch.ones(dim))
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dim, hidden), torch.nn.GELU(), torch.nn.Dropout(dropout), torch.nn.Linear(hidden, 1))

    # 특징의 마지막 dim 개만 씀 (중간층 특징에서 마지막 층만 쓰는 판단층과 같이 쓰기 위함)
    def forward(self, x):  # x: (..., dim) → 실사 logit (..., 1)
        return self.net((x[..., -self.dim:] - self.mu) / self.sd)


# 샘플 가중치: 실사·AI 균형(balanced) × 원본(orig) 사진은 orig_weight 배
def sample_weights(y: np.ndarray, is_orig: np.ndarray, orig_weight: float) -> np.ndarray:
    # sklearn class_weight="balanced" 와 같은 식: n / (2 × 그 클래스 수)
    w = np.empty(len(y), dtype=np.float32)
    for c in (0, 1):
        m = y == c
        w[m] = len(y) / (2 * max(1, m.sum()))
    return w * np.where(is_orig, orig_weight, 1.0).astype(np.float32)


# MLP 학습 (AdamW + OneCycle, 큰 데이터는 float16 으로 받아 배치마다 float32 로 바꿈)
def train(X: np.ndarray, y_real: np.ndarray, w: np.ndarray, hidden: int = 1024, dropout: float = 0.3,
          weight_decay: float = 1e-3, lr: float = 1e-3, epochs: int = 10, batch: int = 1024, seed: int = 42,
          device: str | None = None, log=print) -> MLPHead:
    """X: (N, dim) float32 · y_real: 1 = 실사, 0 = AI · w: 사진별 가중치"""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = MLPHead(X.shape[1], hidden, dropout)
    # 평균·표준편차를 나눠서 계산 (X 가 float16 이어도 메모리를 크게 쓰지 않게)
    s1 = np.zeros(X.shape[1]); s2 = np.zeros(X.shape[1])
    for i in range(0, len(X), 8192):
        c = X[i:i + 8192].astype(np.float64)
        s1 += c.sum(0); s2 += (c * c).sum(0)
    mu = s1 / len(X)
    sd = np.sqrt(np.maximum(s2 / len(X) - mu * mu, 0)) + 1e-6
    model.mu.copy_(torch.from_numpy(mu.astype(np.float32)))
    model.sd.copy_(torch.from_numpy(sd.astype(np.float32)))
    model.to(device)
    Xt, yt, wt = torch.from_numpy(X), torch.from_numpy(y_real.astype(np.float32)), torch.from_numpy(w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * ((len(X) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    lossf = torch.nn.BCEWithLogitsLoss(reduction="none")
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X), generator=g)
        tot = 0.0
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            xb, yb, wb = Xt[idx].to(device).float(), yt[idx].to(device), wt[idx].to(device)
            loss = (lossf(model(xb).squeeze(-1), yb) * wb).sum() / wb.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        log(f"    epoch {ep + 1}/{epochs} · loss {tot / len(X):.4f}")
    return model.cpu().eval()


@torch.inference_mode()
def predict(model: MLPHead, X: np.ndarray, batch: int = 4096) -> np.ndarray:
    """실사 확률 (N,)"""
    model.eval()
    out = [torch.sigmoid(model(torch.from_numpy(X[i:i + batch]).float())).squeeze(-1).numpy() for i in range(0, len(X), batch)]
    return np.concatenate(out) if out else np.empty(0, dtype=np.float32)


# 저장 (가중치 + 설정 + meta 정보)
def save(model: MLPHead, path: Path, **meta) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "dim": model.dim, "hidden": model.hidden, "dropout": model.dropout, **meta}, path)


# 저장한 MLP 불러오기 (평가 모드)
def load(path: Path) -> MLPHead:
    d = torch.load(path, map_location="cpu", weights_only=False)
    m = MLPHead(d["dim"], d["hidden"], d["dropout"])
    m.load_state_dict(d["state_dict"])
    return m.eval()
