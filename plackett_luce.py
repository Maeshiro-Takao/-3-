"""
Plackett-Luce モデルによる3連単確率計算（120通り）。

LightGBM Ranker の艇別スコアを入力し、明示的な PL 式で確率を算出する。
"""
from __future__ import annotations

import numpy as np


def all_trifecta_combos() -> list[tuple[int, int, int]]:
    return [
        (i, j, k)
        for i in range(1, 7)
        for j in range(1, 7)
        if j != i
        for k in range(1, 7)
        if k not in (i, j)
    ]


def combo_str(combo: tuple[int, int, int]) -> str:
    return f"{combo[0]}-{combo[1]}-{combo[2]}"


def plackett_luce_trifecta_probs(boat_scores: dict[int, float]) -> dict[tuple[int, int, int], float]:
    """
    6艇のスコアから3連単120通りの確率を計算する。

    boat_scores: {艇番(1-6): スコア}
    """
    boats = sorted(boat_scores.keys())
    if len(boats) != 6:
        raise ValueError(f"6艇分のスコアが必要です: {len(boats)}艇")

    exp_scores = {b: np.exp(boat_scores[b] - max(boat_scores.values())) for b in boats}
    results: dict[tuple[int, int, int], float] = {}

    for first, second, third in all_trifecta_combos():
        p1 = exp_scores[first] / sum(exp_scores[b] for b in boats)
        rem1 = [b for b in boats if b != first]
        p2 = exp_scores[second] / sum(exp_scores[b] for b in rem1)
        rem2 = [b for b in rem1 if b != second]
        p3 = exp_scores[third] / sum(exp_scores[b] for b in rem2)
        results[(first, second, third)] = p1 * p2 * p3

    total = sum(results.values())
    if total > 0:
        results = {k: v / total for k, v in results.items()}
    return results


def rank_trifecta(prob_map: dict[tuple[int, int, int], float]) -> list[tuple[tuple[int, int, int], float]]:
    return sorted(prob_map.items(), key=lambda x: x[1], reverse=True)


def top_n_combos(
    prob_map: dict[tuple[int, int, int], float],
    n: int,
) -> list[tuple[int, int, int]]:
    return [c for c, _ in rank_trifecta(prob_map)[:n]]
