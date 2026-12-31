"""選手データCSVのfan由来列を「適用期間」ルールで再結合する。

級別審査の公式サイクル:
  前期審査 5/1〜10/31 → 翌年 1/1〜6/30 に適用（前年10月版 fanファイル）
  後期審査 11/1〜翌4/30 → 同年 7/1〜12/31 に適用（当年4月版 fanファイル）

選手データ/{場}_{年}_{前期|後期}_選手データ.csv の fan由来列
（級・身長・体重・今期能力指数・平均スタートタイミング・コース別成績）を
適用期間に対応する fanファイルの値で置き換える。未収録選手は NA。
それ以外の列（勝率・当地勝率・モーター/ボート成績等）は変更しない。

使い方:
    python レースデータ抽出コード/ReattachFanPD.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from 気象データ.レースデータ抽出コード.ExtRD import extract_player_records  # noqa: E402

BASE = Path(__file__).resolve().parent.parent
PLAYER_DIR = BASE / "選手データ"


def _insert_ability_col(df: pd.DataFrame) -> pd.DataFrame:
    if "今期能力指数" in df.columns:
        cols = [c for c in df.columns if c != "今期能力指数"]
        if "体重" in cols:
            i = cols.index("体重") + 1
            cols.insert(i, "今期能力指数")
        else:
            cols.append("今期能力指数")
        return df[cols]
    return df


def attach_ability_index(df: pd.DataFrame, fan_df: pd.DataFrame) -> pd.DataFrame:
    """適用期間で 今期能力指数 を結合する（ベクトル化）。他列は触らない。"""
    r = df.copy()
    dt = pd.to_datetime(r["開催日"])
    year = dt.dt.year
    early = dt.dt.month <= 6
    key = pd.DataFrame({
        "登番": pd.to_numeric(r["登番"], errors="coerce"),
        "算出期間自": pd.to_datetime(
            np.where(early, (year - 1).astype(str) + "-05-01", (year - 1).astype(str) + "-11-01")
        ),
        "算出期間至": pd.to_datetime(
            np.where(early, (year - 1).astype(str) + "-10-31", year.astype(str) + "-04-30")
        ),
    })
    lookup = fan_df[["登番", "算出期間自", "算出期間至", "今期能力指数"]].copy()
    lookup["登番"] = pd.to_numeric(lookup["登番"], errors="coerce")
    mapped = key.merge(lookup, on=["登番", "算出期間自", "算出期間至"], how="left")
    r["今期能力指数"] = mapped["今期能力指数"].to_numpy()
    return _insert_ability_col(r)


def main() -> None:
    print("fanファイル読込（旧410バイト形式含む）...")
    records = extract_player_records(range(12, 27))
    fan_df = pd.DataFrame(records)
    fan_df["算出期間自"] = pd.to_datetime(fan_df["算出期間自"])
    fan_df["算出期間至"] = pd.to_datetime(fan_df["算出期間至"])
    print(f"  {len(fan_df)}レコード  今期能力指数NA {fan_df['今期能力指数'].isna().mean():.1%}")

    paths = sorted(PLAYER_DIR.glob("*_*_*_選手データ.csv"))
    print(f"対象CSV {len(paths)}")
    for path in paths:
        df = pd.read_csv(path, low_memory=False)
        updated = attach_ability_index(df, fan_df)
        na = int(updated["今期能力指数"].isna().sum()) if "今期能力指数" in updated.columns else len(updated)
        updated.to_csv(path, index=False, encoding="UTF-8-sig")
        print(f"  {path.name}: {len(updated)}行 / 指数NA {na}行")

    print("完了")


if __name__ == "__main__":
    main()
