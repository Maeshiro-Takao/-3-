"""場別の選手データを、丸亀選手CSVと同じ列で作成する。

入力: レースデータ/{場}_{年}_{前期|後期}_レースデータ.csv
出力: 選手データ/{場}_{年}_{前期|後期}_選手データ.csv

  fan由来: 選手名,級,身長,体重,平均ST,コース成績（適用期間ルール）
  計算: 勝率/連対率, 当地*, モーター*, ボート*, 算出期間

使い方:
    python レースデータ抽出コード/BuildVenuePlayerPD.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from 気象データ.レースデータ抽出コード.CalcRD import (  # noqa: E402
    BOAT_COLS,
    COMPUTED_COLUMNS,
    LOCAL_COLS,
    MOTOR_COLS,
    NATIONAL_COLS,
    PERIOD_COLS,
    RACE_KEY,
    RACE_ROW_KEY,
    _prepare_national_history,
    compute,
)
from 気象データ.レースデータ抽出コード.ExtRD import (  # noqa: E402
    PLAYER_EXTRACT_COLS,
    extract_history_dataframe,
    extract_player_records,
    load_grade_race_table,
)
from 気象データ.レースデータ抽出コード.ExtractAllVenuesRD import VENUE_NAMES  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
RACE_DIR = BASE / "レースデータ"
PLAYER_DIR = BASE / "選手データ"
HISTORY_YEARS = range(10, 26)
HIST_CACHE = Path("/tmp/boat_national_hist.pkl")

NAME_TO_CODE = {name: code for code, name in VENUE_NAMES.items()}

FAN_COLS = ["選手名"] + PLAYER_EXTRACT_COLS
PLAYER_OUT_COLS = (
    RACE_ROW_KEY
    + ["登番", "選手名", "級", "身長", "体重", "今期能力指数"]
    + NATIONAL_COLS
    + LOCAL_COLS
    + MOTOR_COLS
    + BOAT_COLS
    + ["平均スタートタイミング"]
    + [
        col
        for c in range(1, 7)
        for col in (
            f"{c}コース進入回数",
            f"{c}コース複勝率",
            f"{c}コース平均スタートタイミング",
            f"{c}コース平均スタート順位",
        )
    ]
    + PERIOD_COLS
)


def clean_name(value) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return None
    text = re.sub(r"\s+", "", str(value).strip())
    return text or None


def load_fan_table() -> pd.DataFrame:
    print("fanファイル読込...")
    records = extract_player_records(range(12, 27))
    df = pd.DataFrame(records)
    df["登番"] = pd.to_numeric(df["登番"], errors="coerce")
    df = df.dropna(subset=["登番"])
    df["登番"] = df["登番"].astype(int)
    df["算出期間自"] = pd.to_datetime(df["算出期間自"])
    df["算出期間至"] = pd.to_datetime(df["算出期間至"])
    df["選手名"] = df["名前漢字"].map(clean_name)
    keep = ["登番", "算出期間自", "算出期間至"] + FAN_COLS
    df = df[keep].drop_duplicates(["登番", "算出期間自", "算出期間至"], keep="last")
    print(f"  {len(df)}レコード")
    return df


def attach_fan(race_df: pd.DataFrame, fan_df: pd.DataFrame) -> pd.DataFrame:
    r = race_df.copy()
    dt = pd.to_datetime(r["開催日"])
    year = dt.dt.year
    early = dt.dt.month <= 6
    r["_自"] = pd.to_datetime(
        np.where(early, (year - 1).astype(str) + "-05-01", (year - 1).astype(str) + "-11-01")
    )
    r["_至"] = pd.to_datetime(
        np.where(early, (year - 1).astype(str) + "-10-31", year.astype(str) + "-04-30")
    )
    r["登番"] = r["登番"].astype(int)
    merged = r.merge(
        fan_df,
        left_on=["登番", "_自", "_至"],
        right_on=["登番", "算出期間自", "算出期間至"],
        how="left",
        suffixes=("", "_fan"),
    )
    return merged.drop(columns=["_自", "_至", "算出期間自_fan", "算出期間至_fan"], errors="ignore")


def load_venue_races(venue: str) -> pd.DataFrame:
    files = sorted(RACE_DIR.glob(f"{venue}_*_レースデータ.csv"))
    if not files:
        return pd.DataFrame()
    parts = [pd.read_csv(p, low_memory=False) for p in files]
    df = pd.concat(parts, ignore_index=True)
    df["開催日"] = pd.to_datetime(df["開催日"])
    df["日目"] = df["日目"].astype(int)
    df["レース"] = df["レース"].astype(int)
    df["艇"] = df["艇"].astype(int)
    df["登番"] = pd.to_numeric(df["登番"], errors="coerce")
    df = df.dropna(subset=["登番"])
    df["登番"] = df["登番"].astype(int)
    return df


def prepare_history(grade_df: pd.DataFrame) -> pd.DataFrame:
    if HIST_CACHE.exists():
        print(f"全国履歴キャッシュ読込: {HIST_CACHE}")
        hist = pd.read_pickle(HIST_CACHE)
        print(f"  完走履歴 {len(hist):,}行")
        return hist
    print(f"全国履歴読込: {HISTORY_YEARS.start + 2000}〜{HISTORY_YEARS.stop - 1 + 2000}年...")
    raw = extract_history_dataframe(HISTORY_YEARS)
    if len(raw) == 0:
        raise ValueError("全国成績履歴が空です。")
    print(f"  履歴 {len(raw):,}行 / 準備中...")
    hist = _prepare_national_history(raw, grade_df)
    hist.to_pickle(HIST_CACHE)
    print(f"  完走履歴 {len(hist):,}行")
    return hist


def save_venue_players(df: pd.DataFrame, venue: str) -> None:
    PLAYER_DIR.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out["開催日"] = pd.to_datetime(out["開催日"]).dt.strftime("%Y-%m-%d")
    for col in PLAYER_OUT_COLS:
        if col not in out.columns:
            out[col] = pd.NA
    out = out[PLAYER_OUT_COLS]
    dt = pd.to_datetime(out["開催日"])
    out["_年"] = dt.dt.year
    out["_期"] = np.where(dt.dt.month <= 6, "前期", "後期")
    for (year, term), g in out.groupby(["_年", "_期"], sort=True):
        path = PLAYER_DIR / f"{venue}_{int(year)}_{term}_選手データ.csv"
        g.drop(columns=["_年", "_期"]).to_csv(path, index=False, encoding="UTF-8-sig")
        print(f"    {path.name}: {len(g)}行")


def main() -> None:
    grade_df = load_grade_race_table()
    fan_df = load_fan_table()
    national_hist = prepare_history(grade_df)

    venues = sorted(
        {p.name.split("_")[0] for p in RACE_DIR.glob("*_*_*_レースデータ.csv")}
    )
    print(f"対象場: {len(venues)} {venues}")

    for venue in venues:
        code = NAME_TO_CODE.get(venue)
        if code is None:
            print(f"  スキップ（未知の場名）: {venue}")
            continue
        races = load_venue_races(venue)
        if len(races) == 0:
            print(f"  {venue}: レースなし")
            continue
        print(f"  {venue} ({code}): {len(races):,}行 勝率計算...")
        extracted = races[RACE_ROW_KEY + ["着", "登番", "モーター", "ボート"]].copy()
        extracted["開催日"] = pd.to_datetime(extracted["開催日"]).dt.strftime("%Y-%m-%d")
        computed, _ = compute(
            extracted,
            [],
            grade_df,
            history_years=HISTORY_YEARS,
            venue_code=code,
            national_hist=national_hist,
        )
        merged = extracted.merge(computed, on=RACE_ROW_KEY, how="left")
        merged = attach_fan(merged, fan_df)
        save_venue_players(merged, venue)
        na = int(merged["級"].isna().sum())
        print(f"    未収録NA {na}行")

    print("完了")


if __name__ == "__main__":
    main()
