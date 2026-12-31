from __future__ import annotations

import itertools

import torch
import torch.nn.functional as F

from config import MAX_BOATS


def plackett_luce_nll(z: torch.Tensor, order: torch.Tensor, order_len: torch.Tensor) -> torch.Tensor:
    """
    完走艇の着順全体の Negative Log Likelihood (B,)。

    z:         (B, N)  log(強さ)
    order:     (B, N)  完走艇の枠位置を着順に並べたもの（-1 pad）
    order_len: (B,)    完走艇数
    """
    valid = torch.arange(order.size(1), device=z.device) < order_len[:, None]
    ranked = z.gather(1, order.clamp_min(0)).masked_fill(~valid, -1e9)  # 着順に並べ替え
    # t着の確率 = 強さ_t / (t着以降に残っている艇の強さの和)
    remaining = torch.logcumsumexp(ranked.flip(1), dim=1).flip(1)
    return ((remaining - ranked) * valid).sum(1)


# 3連単の全 6P3 = 120 通り（枠位置の組）と、2着・3着の分母に残る艇
TRIFECTAS = torch.tensor(list(itertools.permutations(range(MAX_BOATS), 3)))
_PICKED = F.one_hot(TRIFECTAS, MAX_BOATS).double()  # (120, 3, 6)
_AFTER_1ST = 1 - _PICKED[:, 0]
_AFTER_2ND = _AFTER_1ST - _PICKED[:, 1]


def trifecta_probs(z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    全120通りの3連単確率 (B, 120)。列は TRIFECTAS の順。空き枠を含む組は 0。

    z:    (B, 6)  log(強さ)
    mask: (B, 6)  出走艇
    """
    s = torch.softmax(z.detach().cpu().double().masked_fill(~mask.cpu(), float("-inf")), dim=1)
    first, second, third = s[:, TRIFECTAS].unbind(-1)
    return first * second / (s @ _AFTER_1ST.T) * third / (s @ _AFTER_2ND.T)
