"""全場の学習済みモデルで SHAP を計算し、全場の出走をまとめて集計する。

説明対象: その艇の1着確率（%）。同じレースの他の艇は実際の入力のまま固定する。
特徴量1つを、過去走から今回までの系列まるごと入れ替える。
レース内で全艇に共通する特徴量（気象・開催日・レース数）は、今回の値を全艇そろえて入れ替える。
比較の基準（背景）は、同じ場のテスト期間から無作為に選んだ別の出走。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import CAT_COLS, DEVICE, MAX_BOATS, NUM_COLS, OUT_DIR, TEST_YEARS, TRAIN_YEARS, list_venues  # noqa: E402
from dataset import OBSERVED_SIZES, RaceData, load_years, prepare  # noqa: E402
from trainer import MODEL_FILE, load_model, predict  # noqa: E402

RACE_COMMON = ["天候", "風向", "風速", "波高", "開催経過日", "レース数"]
GROUPS = {
    "艇番": ["艇番"],
    "選手登録番号": ["選手登録番号"],
    "級（今期〜前々々期）": ["級", "前期級", "前々期級", "前々々期級"],
    "支部・出身地": ["支部", "出身地"],
    "年齢・体重・性別・養成期": ["年齢", "体重", "性別", "養成期"],
    "全国成績（勝率・複勝率など）": ["勝率", "複勝率", "1着回数", "2着回数", "出走回数", "優出回数", "優勝回数"],
    "能力指数": ["今期能力指数", "前期能力指数"],
    "平均スタートタイミング": ["平均スタートタイミング"],
    "展示タイム": ["展示タイム"],
    "モーター・ボート番号": ["モーター番号", "ボート番号"],
    "気象": ["天候", "風向", "風速", "波高"],
    "開催日・レース数": ["開催経過日", "レース数"],
    "選手データあり": ["選手データあり"],
}
GROUP_OF = {name: group for group, names in GROUPS.items() for name in names}


def group_of(name: str) -> str:
    base = name.split("_")[0]
    if base in GROUP_OF:
        return GROUP_OF[base]
    if name.startswith("過去走の"):
        return name
    if base.startswith("モーター"):
        return "モーター成績"
    if base.startswith("ボート"):
        return "ボート成績"
    if re.search(r"(F|L0|L1|S0|S1|S2|K0|K1)回数$", base):
        return "事故・欠場回数"
    if "コース" in base:
        return "コース別成績"
    raise ValueError(f"グループ未定義: {name}")


def parse_args():
    p = argparse.ArgumentParser(description="全場合算の SHAP")
    p.add_argument("--venue", action="append", default=[])
    p.add_argument("--boats", type=int, default=60, help="各場で特徴量ごとに説明する出走数")
    p.add_argument("--group-boats", type=int, default=120, help="各場でグループごとに説明する出走数")
    p.add_argument("--permutations", type=int, default=2, help="1出走あたりの並べ替え回数（往復）")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=DEVICE)
    p.add_argument("--dry-run", action="store_true", help="保存しない")
    return p.parse_args()


def feature_layout(observed: list[str]):
    """特徴量名と、入力の各列がどの特徴量に属するか"""
    names = [*CAT_COLS, *NUM_COLS]
    owner = list(range(len(names)))
    for f in observed:
        owner += [len(names)] * OBSERVED_SIZES[f]
        names.append(f"過去走の{f}")
    return names, np.asarray(owner)


class VenueExplainer:
    def __init__(self, model, data: RaceData, observed: list[str], device: str):
        self.model, self.data, self.device = model, data, device
        self.names, self.owner = feature_layout(observed)
        self.common = np.array([self.names[o] in RACE_COMMON for o in self.owner])
        self.n_cat = len(CAT_COLS)
        self.steps = data.runs.size(-1)
        self.z = predict(model, data, True).double()

    def sequence(self, race, slot) -> torch.Tensor:
        """(T, 列数)。カテゴリID・数値・過去走の結果を横に並べる。"""
        runs = self.data.runs[race, slot]
        obs = self.data.observed[runs].clone()
        obs[-1] = 0
        return torch.cat([self.data.cat[runs].float(), self.data.num[runs], obs], dim=-1).to(self.device)

    @torch.no_grad()
    def strength(self, x: torch.Tensor) -> torch.Tensor:
        out = []
        for part in x.split(4096):
            cat = part[..., :self.n_cat].round().long()[:, None]
            run_len = torch.full((len(part), 1), self.steps, device=self.device)
            out.append(self.model(cat, part[:, None, :, self.n_cat:], run_len)[:, 0])
        return torch.cat(out).double().cpu()

    def explain(self, race: int, slot: int, backgrounds: list, unit_of: np.ndarray,
                permutations: int, seed: int) -> np.ndarray:
        """unit_of: 入力の各列 → SHAP を求める単位の番号"""
        n_units = int(unit_of.max()) + 1
        target = self.sequence(race, slot)
        sources = torch.stack([target, *[self.sequence(r, s) for r, s in backgrounds]])  # 0 が対象
        units = torch.as_tensor(unit_of, device=self.device)
        common_cols = np.flatnonzero(self.common)
        common_units = sorted(set(unit_of[common_cols].tolist()))
        others = [s for s in range(MAX_BOATS) if s != slot]
        other_seq = torch.stack([self.sequence(race, s) for s in others])
        other_cache: dict[tuple, float] = {}

        def other_logsum(keys: np.ndarray) -> torch.Tensor:
            keys = [tuple(k) for k in keys.tolist()]
            new = [k for k in dict.fromkeys(keys) if k not in other_cache]
            if new:
                seq = other_seq[None].repeat(len(new), 1, 1, 1)
                src = torch.as_tensor(np.asarray(new), device=self.device)  # (K, 共通単位数)
                pos = {u: i for i, u in enumerate(common_units)}
                col_src = src[:, [pos[unit_of[c]] for c in common_cols]]
                cols = torch.as_tensor(common_cols, device=self.device)
                seq[:, :, -1, cols] = sources[col_src, -1, cols][:, None]
                z = self.strength(seq.flatten(0, 1)).view(len(new), len(others))
                other_cache.update(zip(new, torch.logsumexp(z, 1).tolist()))
            return torch.tensor([other_cache[k] for k in keys], dtype=torch.float64)

        def win_prob(ids: np.ndarray) -> np.ndarray:
            ids = np.rint(ids).astype(np.int64)
            src = torch.as_tensor(ids, device=self.device)[:, units]  # (n, 列数)
            x = sources[src[:, None, :], torch.arange(self.steps, device=self.device)[None, :, None],
                        torch.arange(src.size(1), device=self.device)]
            z = self.strength(x)
            return (100 * torch.sigmoid(z - other_logsum(ids[:, common_units]))).numpy()

        bg = np.repeat(np.arange(1, len(sources), dtype=np.float64)[:, None], n_units, axis=1)
        explainer = shap.explainers.Permutation(win_prob, shap.maskers.Independent(bg), seed=seed)
        values = explainer(np.zeros((1, n_units)), max_evals=permutations * (2 * n_units + 1),
                           batch_size=2 * n_units + 1, silent=True)
        return np.asarray(values.values[0], dtype=np.float64)


def explain_venue(venue: str, args, seed: int):
    model, cfg = load_model(venue, args.device)
    model.eval()
    observed = cfg["params"]["observed_features"]
    data = RaceData(
        prepare(load_years(TEST_YEARS, venue)), cfg["encoders"], cfg["means"], cfg["stds"],
        history=prepare(load_years(TRAIN_YEARS, venue)), history_runs=int(cfg["history_runs"]),
        observed_features=observed,
    )
    ex = VenueExplainer(model, data, observed, args.device)
    # 系列の長さをそろえるため、6艇とも過去走がそろったレースから選ぶ
    full = (data.run_len == ex.steps).all(1)
    pool = [(int(r), s) for r in torch.nonzero(full)[:, 0] for s in range(MAX_BOATS)]
    rng = np.random.default_rng(seed)

    groups = list(dict.fromkeys(group_of(n) for n in ex.names))
    group_unit = np.array([groups.index(group_of(ex.names[o])) for o in ex.owner])

    def run(n, unit_of, n_bg, permutations):
        rows, chosen = [], []
        for i in rng.choice(len(pool), size=min(n, len(pool)), replace=False):
            race, slot = pool[i]
            bgs = []
            while len(bgs) < n_bg:
                b = pool[rng.integers(len(pool))]
                if b[0] != race:
                    bgs.append(b)
            rows.append(ex.explain(race, slot, bgs, unit_of, permutations, int(rng.integers(2**31))))
            chosen.append((race, slot))
        return np.stack(rows), chosen

    feat, chosen = run(args.boats, ex.owner, 1, args.permutations)
    grouped, _ = run(args.group_boats, group_unit, 2, args.permutations * 2)

    # 向きを見るための値。数値は今回の値、過去走の着順・STは過去走の平均
    seq = torch.stack([ex.sequence(r, s) for r, s in chosen]).cpu().numpy()
    value = np.full(feat.shape, np.nan)
    n_cat = len(CAT_COLS)
    value[:, n_cat:n_cat + len(NUM_COLS)] = seq[:, -1, n_cat:n_cat + len(NUM_COLS)]
    for f in ("着順", "ST"):
        if f in observed:
            j = ex.names.index(f"過去走の{f}")
            col = np.flatnonzero(ex.owner == j)[0]
            value[:, j] = seq[:, :-1, col].mean(1)
    lanes = np.array([int(data.boats[r, s]) for r, s in chosen])
    return {"names": ex.names, "groups": groups, "feat": feat, "grouped": grouped,
            "value": value, "lanes": lanes, "coverage": float(full.double().mean())}


def summarize(names: list[str], per_venue: list[np.ndarray], key: str) -> pd.DataFrame:
    allv = np.concatenate(per_venue)
    imp = np.abs(allv).mean(0)
    # 場ごとの重要度のばらつきから、全場平均の標準誤差を見積もる
    venue_imp = np.stack([np.abs(v).mean(0) for v in per_venue])
    se = venue_imp.std(0, ddof=1) / np.sqrt(len(per_venue)) if len(per_venue) > 1 else np.zeros_like(imp)
    return pd.DataFrame({key: names, "平均絶対SHAP(pt)": imp, "標準誤差": se,
                         "割合(%)": 100 * imp / imp.sum(), "出走数": len(allv)})


def main():
    args = parse_args()
    venues = args.venue or [v for v in list_venues() if (OUT_DIR / v / MODEL_FILE).exists()]
    print("SHAP対象:", " ".join(venues), flush=True)
    results = []
    for i, venue in enumerate(venues):
        start = time.monotonic()
        results.append(explain_venue(venue, args, args.seed + i))
        print(f"  {venue} 完了 ({time.monotonic() - start:.0f}秒)", flush=True)

    names, groups = results[0]["names"], results[0]["groups"]
    feat = np.concatenate([r["feat"] for r in results])
    value = np.concatenate([r["value"] for r in results])
    lanes = np.concatenate([r["lanes"] for r in results])

    table = summarize(names, [r["feat"] for r in results], "特徴量")
    table.insert(1, "グループ", [group_of(n) for n in names])
    corr = []
    for j in range(len(names)):
        v, s = value[:, j], feat[:, j]
        ok = np.isfinite(v).all() and v.std() > 0 and s.std() > 0
        corr.append(pd.Series(v).corr(pd.Series(s), method="spearman") if ok else np.nan)
    table["値とSHAPの順位相関"] = corr
    table = table.sort_values("平均絶対SHAP(pt)", ascending=False)
    gtable = summarize(groups, [r["grouped"] for r in results], "グループ")
    gtable.insert(1, "特徴量数", [sum(group_of(n) == g for n in names) for g in groups])
    gtable = gtable.sort_values("平均絶対SHAP(pt)", ascending=False)
    lane = pd.DataFrame({"艇番": lanes, "SHAP(pt)": feat[:, names.index("艇番")]})
    lane = lane.groupby("艇番")["SHAP(pt)"].agg(["mean", "size"]).rename(
        columns={"mean": "平均SHAP(pt)", "size": "出走数"}).reset_index()

    print(gtable.round(3).to_string(index=False))
    print(table.head(30).round(3).to_string(index=False))
    print(lane.round(2).to_string(index=False))
    if args.dry_run:
        return
    table.round(5).to_csv(OUT_DIR / "shap_全体.csv", index=False, encoding="utf-8-sig")
    gtable.round(5).to_csv(OUT_DIR / "shap_全体_グループ.csv", index=False, encoding="utf-8-sig")
    lane.round(3).to_csv(OUT_DIR / "shap_全体_艇番.csv", index=False, encoding="utf-8-sig")
    meta = {
        "method": "shap.explainers.Permutation",
        "target": "1着確率(%)",
        "features": "特徴量ごとに過去走から今回までの系列を入れ替える",
        "background": "同じ場のテスト期間の別の出走",
        "venues": venues, "boats": len(feat),
        "group_boats": int(sum(len(r["grouped"]) for r in results)),
        "permutations": args.permutations, "seed": args.seed,
        "coverage": float(np.mean([r["coverage"] for r in results])),
    }
    (OUT_DIR / "shap_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved → {OUT_DIR / 'shap_全体.csv'}")


if __name__ == "__main__":
    main()
