from __future__ import annotations

import re
from functools import cache
from typing import Iterator, NamedTuple

import numpy as np
import pandas as pd
import torch

from config import (
    BOAT_DIR, CAT_COLS, HISTORY_RUNS, MAX_BOATS, MOTOR_DIR, NUM_COLS, OBSERVED_FEATURES,
    PLAYER_CAT_COLS, PLAYER_DIR, PLAYER_NUM_COLS, RACE_DIR, RACE_KEY, REL_COLS, WEATHER_DIR,
)

PLAYER_KEY = ["選手登録番号", "適用年", "適用期"]
WEATHER_COLS = ["天候", "風向", "風速", "波高"]


# ---------- 読込・前処理 ----------

@cache
def load_players(year: int, term: str) -> pd.DataFrame:
    """その期に適用される公式の選手データ"""
    name = f"{year}_{term}.csv"
    players = pd.read_csv(PLAYER_DIR / "基本" / name).merge(
        pd.read_csv(PLAYER_DIR / "成績" / name), on=PLAYER_KEY, validate="one_to_one"
    )
    players = players[PLAYER_KEY + PLAYER_CAT_COLS + PLAYER_NUM_COLS]
    players[PLAYER_CAT_COLS] = players[PLAYER_CAT_COLS].fillna("なし").astype(str)
    players[PLAYER_CAT_COLS] = players[PLAYER_CAT_COLS].mask(players[PLAYER_CAT_COLS].isin(["", "nan"]), "なし")
    players[PLAYER_NUM_COLS] = players[PLAYER_NUM_COLS].astype(np.float32)
    return players.assign(選手データあり=np.float32(1))


def parse_start(values: pd.Series) -> pd.Series:
    """スタートタイミングを秒に。F0.01 → -0.01、L1.05 → 1.05、記録なしは NaN"""
    text = values.fillna("").astype(str)
    seconds = pd.to_numeric(text.str.lstrip("FL"), errors="coerce")
    return seconds.where(~text.str.startswith("F"), -seconds)


def load_years(years, venue: str) -> pd.DataFrame:
    """競争成績に気象（レースID）と選手（選手登録番号＋適用年・期）をつなぐ"""
    race_path = RACE_DIR / f"{venue}.csv"
    if not race_path.exists():
        return pd.DataFrame()
    race = pd.read_csv(race_path, usecols=lambda c: c not in ("レース場ID", "選手名"),
                       dtype={"着順": str, "スタートタイミング": str, "決まり手": str})
    date = pd.to_datetime(race["開催日"])
    race = race[date.dt.year.isin(list(years))].copy()
    if race.empty:
        return race
    date = date[race.index]
    race["スタートタイミング"] = parse_start(race["スタートタイミング"])
    race["適用年"] = date.dt.year
    race["適用期"] = np.where(date.dt.month <= 6, "前期", "後期")

    weather = pd.read_csv(WEATHER_DIR / f"{venue}.csv", usecols=[RACE_KEY, *WEATHER_COLS])
    race = race.merge(weather, on=RACE_KEY, how="left", validate="many_to_one")
    if race["天候"].isna().any():
        raise ValueError(f"{venue}: 気象データがないレースがあります")

    terms = race[["適用年", "適用期"]].drop_duplicates().itertuples(index=False)
    players = pd.concat([load_players(int(y), t) for y, t in terms], ignore_index=True)
    race = race.merge(players, on=PLAYER_KEY, how="left", validate="many_to_one")
    race["選手データあり"] = race["選手データあり"].fillna(0)
    race = attach_equipment(race, MOTOR_DIR / f"{venue}.csv", "モーター")
    race = attach_equipment(race, BOAT_DIR / f"{venue}.csv", "ボート")
    return race.drop(columns=["適用年", "適用期"])


def attach_equipment(race: pd.DataFrame, path, prefix: str) -> pd.DataFrame:
    """モーターまたはボートの、そのレースより前の成績をつなぐ。履歴なしの率は欠損のまま残す。"""
    cols = ["出走回数", "2連対率", "3連対率", "履歴あり"]
    equipment = pd.read_csv(path, usecols=["レースID", "艇番", *cols])
    equipment = equipment.rename(columns={c: f"{prefix}{c}" for c in cols})
    race = race.merge(equipment, on=["レースID", "艇番"], how="left", validate="one_to_one")
    if race[f"{prefix}履歴あり"].isna().any():
        raise ValueError(f"{path}: 競争成績と対応しない行があります")
    return race


def mark(v) -> str:
    if pd.isna(v):
        return ""
    s = str(v).strip().upper()
    return str(int(s)) if s.isdigit() else s


def is_absent(m: str) -> bool:
    return bool(re.fullmatch(r"K\d*", m))


def is_finish(m: str) -> bool:
    return m in {"1", "2", "3", "4", "5", "6"}


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """欠場除外。完走3艇未満のレース除外。レース内は艇番順に並べる。"""
    d = df.copy()
    d["_mark"] = d["着順"].map(mark)
    d = d.loc[~d["_mark"].map(is_absent)].copy()
    d["_fin"] = d["_mark"].map(is_finish)
    d["_place"] = pd.to_numeric(d["_mark"].where(d["_fin"]), errors="coerce")
    n_fin = d.groupby(RACE_KEY)["_fin"].transform("sum")
    d = d.loc[n_fin >= 3].sort_values([RACE_KEY, "艇番"]).reset_index(drop=True)
    d["__year"] = pd.to_datetime(d["開催日"]).dt.year
    return d


# ---------- 特徴量 ----------

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    extra = {"開催経過日": (pd.to_datetime(d["開催日"]) - pd.Timestamp("2012-01-01")).dt.days}
    race = d[RACE_KEY]
    for col in REL_COLS:
        v = pd.to_numeric(d[col], errors="coerce") if col in d.columns else pd.Series(np.nan, index=d.index)
        extra[f"{col}_レース内順位"] = v.groupby(race).rank("min")
        extra[f"{col}_レース内差"] = v - v.groupby(race).transform("mean")
    return pd.concat([d, pd.DataFrame(extra, index=d.index)], axis=1)


def category(values: pd.Series) -> pd.Series:
    text = values.astype(object).where(values.notna(), "なし").astype(str)
    return text.mask(text.isin(["", "nan", "None"]), "なし")


def fit_encoders(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """カテゴリ値 → ID。0 は未知の値。"""
    return {
        col: {"__UNK__": 0, **{v: i for i, v in enumerate(sorted(category(df[col]).unique()), 1)}}
        for col in CAT_COLS
    }


def encode_cats(df: pd.DataFrame, enc: dict[str, dict[str, int]]) -> np.ndarray:
    return np.stack(
        [category(df[col]).map(enc[col]).fillna(0).to_numpy(dtype=np.int64) for col in CAT_COLS],
        axis=1,
    )


def numeric_matrix(df: pd.DataFrame, means: np.ndarray | None, stds: np.ndarray | None):
    """数値特徴量を標準化。欠損は学習時の平均で埋め、0とは別に扱う。"""
    x = df.reindex(columns=NUM_COLS)
    arr = x.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    if means is None:
        means = np.nanmean(arr, axis=0)
        stds = np.nanstd(arr, axis=0)
        means = np.where(np.isfinite(means), means, 0.0)
        stds = np.where(stds < 1e-6, 1.0, stds)
    filled = np.where(np.isnan(arr), means, arr)
    return ((filled - means) / stds).astype(np.float32), means.astype(np.float32), stds.astype(np.float32)


def build_feature_store(df: pd.DataFrame):
    """学習用に encoder / 正規化統計を構築"""
    feat = add_features(df)
    _, means, stds = numeric_matrix(feat, None, None)
    return fit_encoders(feat), means, stds


def vocab_sizes(enc: dict[str, dict[str, int]]) -> list[int]:
    return [max(enc[c].values()) + 1 for c in CAT_COLS]


# ---------- 時系列（選手ごとの出走順） ----------

def run_windows(df: pd.DataFrame, history_runs: int) -> np.ndarray:
    """各行について、同じ選手の過去走 → 今回の行位置を返す。右側は -1 pad。"""
    if history_runs < 0:
        raise ValueError("history_runs は0以上で指定してください")
    # エンコード後の未知ID (0) で異なる新人選手をまとめない。
    runs = df[["選手登録番号", "開催日", "レース数"]].reset_index(drop=True)
    runs["開催日"] = pd.to_datetime(runs["開催日"])
    runs["レース数"] = pd.to_numeric(runs["レース数"])
    if runs.dropna(subset=["選手登録番号"]).duplicated().any():
        raise ValueError("同じ選手の同日・同レースの出走が重複しています")
    runs = runs.sort_values(["選手登録番号", "開催日", "レース数"])
    positions = runs.index.to_numpy()
    windows = np.full((len(df), history_runs + 1), -1, dtype=np.int64)
    # 欠損IDは今回だけを使う。各選手の先頭より前を参照しない。
    previous = runs.groupby("選手登録番号", sort=False).cumcount().fillna(0)
    back = previous.clip(upper=history_runs).to_numpy(dtype=np.int64)
    starts = np.arange(len(runs)) - back
    for offset in range(history_runs + 1):
        valid = back >= offset
        windows[positions[valid], offset] = positions[starts[valid] + offset]
    return windows


# ---------- 実測値（過去走の結果） ----------

WINNING_MOVES = ["逃げ", "差し", "まくり", "まくり差し", "抜き", "恵まれ"]
OBSERVED_SIZES = {"着順": 3, "進入": 6, "ST": 2, "決まり手": 6}


def observed_results(df: pd.DataFrame, features: list[str]) -> np.ndarray:
    """各出走の結果 (行数, sum(OBSERVED_SIZES))。値がない項目は 0。"""
    race = df[RACE_KEY]
    columns = {}
    if "着順" in features:  # 良さ（1着=+1 … 6着=-1） / 完走していない / 実測値あり
        place = df["_place"]
        columns["着順"] = [(3.5 - place) / 2.5, place.isna(), np.ones(len(df))]
    if "進入" in features:  # 実際に走ったコース
        columns["進入"] = [df["進入"] == c for c in range(1, 7)]
    if "ST" in features:  # 早さ（フライングは負の秒数） / レース内の早い順（1位=+1 … 6位=-1）
        start = df["スタートタイミング"]
        columns["ST"] = [((start - 0.17) / 0.075).clip(-3, 3), (3.5 - start.groupby(race).rank()) / 2.5]
    if "決まり手" in features:  # そのレースの1着艇の勝ち方
        columns["決まり手"] = [df["決まり手"] == move for move in WINNING_MOVES]
    values = [np.asarray(c, dtype=np.float32) for f in features for c in columns[f]]
    return np.nan_to_num(np.stack(values, axis=1)) if values else np.zeros((len(df), 0), np.float32)


# ---------- レース単位のデータ ----------

class Batch(NamedTuple):
    cat: torch.Tensor        # (B, 6, T, カテゴリ数)  T は古い順の出走
    num: torch.Tensor        # (B, 6, T, 数値特徴数 + 実測値)
    run_len: torch.Tensor    # (B, 6)  今回を含む系列長
    order: torch.Tensor      # (B, 6)  完走艇の枠位置を着順に並べたもの。-1 pad
    order_len: torch.Tensor  # (B,)    完走艇数


class RaceData:
    """
    レース単位にまとめたテンソル（1レース最大6枠）。

    各艇の入力は「同じ選手の過去 history_runs 走 → 今回」を古い順に並べた系列。
    history には df より前の出走を渡す。年をまたいで履歴をつなぐためで、評価対象にはしない。
    学習の NLL は完走艇（F/L 除外）、3連単確率は出走全艇で計算する。
    """

    def __init__(
        self,
        df: pd.DataFrame,
        enc: dict,
        means: np.ndarray,
        stds: np.ndarray,
        *,
        history: pd.DataFrame | None = None,
        history_runs: int = HISTORY_RUNS,
        observed_features: list[str] = OBSERVED_FEATURES,
    ):
        offset = 0 if history is None else len(history)
        feat = add_features(pd.concat([history, df], ignore_index=True) if offset else df)

        # 特徴量は出走ごとに1行だけ持ち、バッチ取得時に系列へ展開する。末尾はパディング用のゼロ行。
        num, _, _ = numeric_matrix(feat, means, stds)
        self.cat = torch.from_numpy(np.pad(encode_cats(feat, enc), ((0, 1), (0, 0))))
        self.num = torch.from_numpy(np.pad(num, ((0, 1), (0, 0))))
        self.observed = torch.from_numpy(
            np.pad(observed_results(feat, observed_features), ((0, 1), (0, 0)))
        )
        pad_row = len(feat)

        race = df.groupby(RACE_KEY, sort=False)
        race_id, slot = race.ngroup().to_numpy(), race.cumcount().to_numpy()

        def per_race(values: np.ndarray, fill) -> torch.Tensor:
            out = np.full((race.ngroups, MAX_BOATS, *values.shape[1:]), fill, dtype=values.dtype)
            out[race_id, slot] = values
            return torch.from_numpy(out)

        runs = per_race(run_windows(feat, history_runs)[offset:], -1)  # (R, 6, T) cat/num の行番号
        self.run_len = (runs >= 0).sum(-1)
        self.runs = runs.masked_fill(runs < 0, pad_row)
        self.boats = per_race(df["艇番"].to_numpy(dtype=np.int64), 0)
        self.mask = self.boats > 0  # 出走艇

        place = per_race(df["_place"].to_numpy(dtype=np.float64), np.nan)  # F/L と空き枠は NaN
        self.order_len = (~place.isnan()).sum(1)
        order = place.nan_to_num(nan=float("inf")).argsort(dim=1, stable=True)
        self.order = order.masked_fill(torch.arange(MAX_BOATS) >= self.order_len[:, None], -1)
        self.keys = df[[RACE_KEY, "開催日", "レース数"]].drop_duplicates(RACE_KEY).reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.runs)

    def batches(self, batch_size: int, device="cpu", *, shuffle: bool = False,
                observed_rate: float = 0.0) -> Iterator[Batch]:
        """observed_rate: 過去走の結果を入力に含めるレースの割合（残りのレースは 0 埋め）"""
        index = torch.randperm(len(self)) if shuffle else torch.arange(len(self))
        for i in index.split(batch_size):
            runs, run_len = self.runs[i], self.run_len[i]
            # 今回の結果は予測対象なので、過去走のステップだけに入れる。
            use = torch.arange(runs.size(-1)) < run_len[..., None] - 1
            use = use & (torch.rand(len(i)) < observed_rate)[:, None, None]
            num = torch.cat([self.num[runs], self.observed[runs] * use[..., None]], dim=-1)
            yield Batch(*(t.to(device) for t in (
                self.cat[runs], num, run_len, self.order[i], self.order_len[i],
            )))
