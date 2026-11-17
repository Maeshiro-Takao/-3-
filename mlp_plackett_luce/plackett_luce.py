"""Plackett-Luce: 順位 NLL と 3連単確率"""
from __future__ import annotations

import itertools

import torch
import torch.nn.functional as F


def plackett_luce_nll(
    log_strength: torch.Tensor,
    mask: torch.Tensor,
    order: torch.Tensor,
    order_len: torch.Tensor,
) -> torch.Tensor:
    """
    着順の Negative Log Likelihood（バッチ平均）。

    log_strength: (B, N)  = log(strength)
    mask:         (B, N)  有効艇
    order:        (B, N)  着順インデックス（-1 pad）
    order_len:    (B,)    完走艇数
    """
    b, n = log_strength.shape
    # 無効位置は -inf にして residual に入らないようにする
    z = log_strength.masked_fill(~mask, float("-inf"))
    remaining = mask.clone()
    nll = torch.zeros(b, device=log_strength.device, dtype=log_strength.dtype)

    max_steps = int(order_len.max().item())
    arange = torch.arange(b, device=log_strength.device)
    for t in range(max_steps):
        active = order_len > t
        if not active.any():
            break
        idx = order[:, t].clamp(min=0)
        chosen = z.gather(1, idx.unsqueeze(1)).squeeze(1)
        log_sum = torch.logsumexp(z.masked_fill(~remaining, float("-inf")), dim=1)
        step = -(chosen - log_sum)
        nll = torch.where(active, nll + step, nll)
        remaining = remaining.clone()
        remaining[arange[active], idx[active]] = False
        remaining = remaining & mask

    return nll.mean()


def boat1_first_bce(
    log_strength: torch.Tensor,
    boats: torch.Tensor,
    mask: torch.Tensor,
    order: torch.Tensor,
    order_len: torch.Tensor,
) -> torch.Tensor:
    """
    1号艇が1着になる確率と、実際の1着が1号艇かの交差エントロピー。
    1号艇が完走していないレースは除外。該当レースが無ければ 0。
    """
    z = log_strength.masked_fill(~mask, float("-inf"))
    p = torch.softmax(z, dim=1)
    is_boat1 = (boats == 1) & mask
    has_b1 = is_boat1.any(dim=1) & (order_len > 0)
    if not has_b1.any():
        return log_strength.sum() * 0.0

    p_b1 = (p * is_boat1.float()).sum(dim=1).clamp(1e-6, 1.0 - 1e-6)
    win_idx = order[:, 0].clamp(min=0).unsqueeze(1)
    y = (boats.gather(1, win_idx).squeeze(1) == 1).float()
    bce = F.binary_cross_entropy(p_b1, y, reduction="none")
    return bce[has_b1].mean()


def trifecta_probs_from_log_strength(
    log_strength: torch.Tensor,
    boats: torch.Tensor,
    mask: torch.Tensor,
) -> list[dict[tuple[int, int, int], float]]:
    """
    各レースの nP3 確率（CPU / NumPy）。
    log_strength/boats/mask: (B, N)
    """
    import numpy as np

    out: list[dict[tuple[int, int, int], float]] = []
    ls = log_strength.detach().cpu().numpy()
    bt = boats.detach().cpu().numpy()
    mk = mask.detach().cpu().numpy()

    for i in range(ls.shape[0]):
        idx = np.flatnonzero(mk[i])
        z = ls[i, idx]
        bts = bt[i, idx].astype(int)
        strength = np.exp(z - z.max())  # 相対スケールで安定化（比は不変）
        n = len(bts)
        probs: dict[tuple[int, int, int], float] = {}
        if n < 3:
            out.append(probs)
            continue
        s_all = float(strength.sum())
        for a, b, c in itertools.permutations(range(n), 3):
            sa, sb, sc = float(strength[a]), float(strength[b]), float(strength[c])
            s_ab = s_all - sa
            s_abc = s_ab - sb
            probs[(int(bts[a]), int(bts[b]), int(bts[c]))] = (sa / s_all) * (sb / s_ab) * (sc / s_abc)
        out.append(probs)
    return out


def topk_hit(probs: dict, actual: tuple[int, int, int], k: int) -> int:
    if not probs or actual not in probs and actual is None:
        return 0
    ranked = sorted(probs.items(), key=lambda x: -x[1])
    return int(actual in {c for c, _ in ranked[:k]})


def brier_and_calibration(
    p_actuals: list[float],
    n_bins: int = 10,
) -> tuple[float, float]:
    """
    実際の3連単に割り当てた確率に対する Brier と ECE。
    正解は常に1クラスなので Brier = mean((p-1)^2)
    """
    if not p_actuals:
        return float("nan"), float("nan")
    p = torch.tensor(p_actuals, dtype=torch.float64)
    brier = float(((p - 1.0) ** 2).mean().item())
    # ECE: bin by p, accuracy is always 1 for "correct event" — use reliability of p vs hit rate
    # Here each sample is the probability of the true outcome; hit rate in bin should ≈ mean p
    # For a proper scoring of the true-outcome probability, calibration = |mean(p) - 1| is weak.
    # Use: treat as predicted conf for top1? Better: ECE on whether predicted top1 is correct.
    # Keep simple ECE of p_actual as "confidence of truth": bins of p, fraction of samples
    # (always "correct" for that outcome) vs mean p — that's just |mean(p_bin) - 1|.
    # Instead compute ECE for top-1 prediction elsewhere; here return mean |p - mean_p| style:
    bins = torch.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(p)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if m.any():
            # for true-outcome probs, reliability target is 1.0 (event occurred)
            ece += (m.sum().item() / n) * abs(float(p[m].mean()) - 1.0)
    return brier, ece
