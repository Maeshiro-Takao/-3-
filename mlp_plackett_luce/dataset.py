"""データ読込・前処理・RaceDataset"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import (
    CAT_COLS, NUM_COLS, RACE_DIR, RACE_KEY, PLAYER_DIR, REL_COLS, ROW_KEY,
    TERMS, WEATHER_DIR,
)


def mark(v) -> str:
    if pd.isna(v):
        return ""
    s = str(v).strip().upper()
    return str(int(s)) if s.isdigit() else s


def is_absent(m: str) -> bool:
    return bool(re.fullmatch(r"K\d*", m))


def is_finish(m: str) -> bool:
    return m in {"1", "2", "3", "4", "5", "6"}


def load_years(years, venue: str) -> pd.DataFrame:
    """指定場のレースを読む（一般戦・重賞を含む）。他場とは混ぜない。"""
    parts = []
    for y in years:
        for term in TERMS:
            rp = RACE_DIR / f"{venue}_{y}_{term}_レースデータ.csv"
            pp = PLAYER_DIR / f"{venue}_{y}_{term}_選手データ.csv"
            wp = WEATHER_DIR / f"{venue}_{y}_{term}_気象データ.csv"
            if not rp.exists() or not pp.exists():
                continue
            r = pd.read_csv(rp, low_memory=False)
            p = pd.read_csv(pp, low_memory=False)
            merged = r.merge(p, on=ROW_KEY + ["登番"], how="left")
            if wp.exists():
                w = pd.read_csv(wp, low_memory=False)
                merged = merged.merge(w, on=RACE_KEY, how="left")
            parts.append(merged)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """欠場除外。完走3艇未満のレース除外。"""
    d = df.copy()
    if "グレード" not in d.columns:
        d["グレード"] = "一般"
    else:
        d["グレード"] = d["グレード"].fillna("一般").replace("", "一般").astype(str)
    d["_mark"] = d["着"].map(mark)
    d = d.loc[~d["_mark"].map(is_absent)].copy()
    d["_fin"] = d["_mark"].map(is_finish)
    d["_place"] = pd.to_numeric(d["_mark"].where(d["_fin"]), errors="coerce")
    n_fin = d.groupby(RACE_KEY)["_fin"].transform("sum")
    d = d.loc[n_fin >= 3].sort_values(RACE_KEY + ["艇"]).reset_index(drop=True)
    d["__year"] = pd.to_datetime(d["開催日"]).dt.year
    return d


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["開催経過日"] = (pd.to_datetime(d["開催日"]) - pd.Timestamp("2012-01-01")).dt.days
    keys = [d[k] for k in RACE_KEY]
    for col in REL_COLS:
        if col not in d.columns:
            d[f"{col}_レース内順位"] = 0.0
            d[f"{col}_レース内差"] = 0.0
            continue
        v = pd.to_numeric(d[col], errors="coerce").fillna(0.0)
        d[f"{col}_レース内順位"] = v.groupby(keys).rank("min")
        d[f"{col}_レース内差"] = v - v.groupby(keys).transform("mean")
    return d


def fit_encoders(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    enc: dict[str, dict[str, int]] = {}
    for col in CAT_COLS:
        enc[col] = {"__UNK__": 0}
        for i, v in enumerate(sorted(df[col].astype(str).unique()), start=1):
            enc[col][v] = i
    return enc


def encode_cats(df: pd.DataFrame, enc: dict[str, dict[str, int]]) -> np.ndarray:
    cols = []
    for col in CAT_COLS:
        mapped = df[col].astype(str).map(enc[col])
        mapped = mapped.fillna(enc[col]["__UNK__"]).astype(np.int64)
        cols.append(mapped.to_numpy())
    return np.stack(cols, axis=1)


def numeric_matrix(df: pd.DataFrame, means: np.ndarray | None, stds: np.ndarray | None):
    x = df.reindex(columns=NUM_COLS, fill_value=0)
    arr = x.apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    if means is None:
        means = arr.mean(axis=0)
        stds = arr.std(axis=0)
        stds = np.where(stds < 1e-6, 1.0, stds)
    return (arr - means) / stds, means, stds


def actual_trifecta(race: pd.DataFrame) -> tuple[int, int, int] | None:
    fin = race.loc[race["_fin"]].sort_values("_place")
    if len(fin) < 3:
        return None
    return tuple(int(x) for x in fin["艇"].head(3).tolist())


@dataclass
class RaceSample:
    """1レース分"""
    cat: np.ndarray       # (n, n_cat)
    num: np.ndarray       # (n, n_num)
    boats: np.ndarray     # (n,)
    order: np.ndarray     # 完走順のインデックス (n_fin,) 学習用。推論時は空可
    key: tuple


class RaceDataset(Dataset):
    """
    train=True : 完走艇のみ（F/L除外）で NLL 学習
    train=False: 出走全艇（推論・評価）
    """

    def __init__(
        self,
        df: pd.DataFrame,
        enc: dict,
        means: np.ndarray,
        stds: np.ndarray,
        *,
        train: bool,
    ):
        feat = add_features(df)
        self.samples: list[RaceSample] = []
        for key, race in feat.groupby(RACE_KEY, sort=False):
            race = race.reset_index(drop=True)
            use = race.loc[race["_fin"]].reset_index(drop=True) if train else race
            if len(use) < 3:
                continue
            cat = encode_cats(use, enc)
            num, _, _ = numeric_matrix(use, means, stds)
            boats = use["艇"].astype(int).to_numpy()
            if train:
                order = np.argsort(use["_place"].to_numpy())
            else:
                order = np.array([], dtype=np.int64)
            self.samples.append(RaceSample(cat, num, boats, order, key))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> RaceSample:
        return self.samples[i]


def collate_races(batch: list[RaceSample]) -> dict:
    """可変長レースをパディングしてバッチ化"""
    max_n = max(s.cat.shape[0] for s in batch)
    b = len(batch)
    n_cat, n_num = batch[0].cat.shape[1], batch[0].num.shape[1]

    cat = torch.zeros(b, max_n, n_cat, dtype=torch.long)
    num = torch.zeros(b, max_n, n_num, dtype=torch.float32)
    boats = torch.zeros(b, max_n, dtype=torch.long)
    mask = torch.zeros(b, max_n, dtype=torch.bool)
    order = torch.full((b, max_n), -1, dtype=torch.long)
    order_len = torch.zeros(b, dtype=torch.long)
    keys = []

    for i, s in enumerate(batch):
        n = s.cat.shape[0]
        cat[i, :n] = torch.from_numpy(s.cat)
        num[i, :n] = torch.from_numpy(s.num)
        boats[i, :n] = torch.from_numpy(s.boats)
        mask[i, :n] = True
        if s.order.size > 0:
            order[i, : len(s.order)] = torch.from_numpy(s.order.astype(np.int64))
            order_len[i] = len(s.order)
        keys.append(s.key)

    return {
        "cat": cat, "num": num, "boats": boats, "mask": mask,
        "order": order, "order_len": order_len, "keys": keys,
    }


def build_feature_store(df: pd.DataFrame):
    """学習用に encoder / 正規化統計を構築"""
    feat = add_features(df)
    enc = fit_encoders(feat)
    _, means, stds = numeric_matrix(feat, None, None)
    return enc, means, stds


def vocab_sizes(enc: dict[str, dict[str, int]]) -> list[int]:
    return [max(d.values()) + 1 for d in (enc[c] for c in CAT_COLS)]
