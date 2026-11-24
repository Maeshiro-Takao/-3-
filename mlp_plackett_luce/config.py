"""パス・特徴量定義"""
from __future__ import annotations

from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
RACE_DIR = BASE / "レースデータ"
PLAYER_DIR = BASE / "選手データ"
WEATHER_DIR = BASE / "気象データ"
TERMS = ["前期", "後期"]  # 前期: 1/1〜6/30, 後期: 7/1〜12/31

OUT_DIR = BASE / "models" / "3連単予想_mlp"


def list_venues() -> list[str]:
    return sorted({p.name.split("_")[0] for p in RACE_DIR.glob("*_*_*_レースデータ.csv")})


def venue_out_dir(venue: str) -> Path:
    return OUT_DIR / venue


def venue_train_dir(venue: str) -> Path:
    return venue_out_dir(venue) / "学習"


def venue_test_dir(venue: str) -> Path:
    return venue_out_dir(venue) / "テスト"

RACE_KEY = ["開催日", "日目", "レース"]
ROW_KEY = RACE_KEY + ["艇"]

TRAIN_YEARS = range(2012, 2025)
TEST_YEARS = range(2025, 2026)
TOP_N = [1, 3, 5, 10]
# 1号艇が1着かの補助BCE。0 でオフ（元の PL のみに戻せる）
AUX_BOAT1_WEIGHT = 0.5

# カテゴリ（Embedding）: コース=艇番
CAT_COLS = ["登番", "モーター", "ボート", "級", "グレード", "天気", "風向", "艇"]

REL_COLS = [
    "展示", "勝率", "2連率", "3連率", "今期能力指数", "当地勝率", "当地2連率", "当地3連率",
    "モーター勝率", "モーター2連率", "モーター3連率",
    "ボート勝率", "ボート2連率", "ボート3連率", "平均スタートタイミング",
    *[f"{c}コース複勝率" for c in range(1, 7)],
]

NUM_COLS = (
    ["開催経過日", "展示", "風速", "波高", "体重", "勝率", "2連率", "3連率", "今期能力指数",
     "当地勝率", "当地2連率", "当地3連率",
     "モーター勝率", "モーター2連率", "モーター3連率",
     "ボート勝率", "ボート2連率", "ボート3連率", "平均スタートタイミング"]
    + [f"{c}コース進入回数" for c in range(1, 7)]
    + [f"{c}コース複勝率" for c in range(1, 7)]
    + [f"{c}コース平均スタートタイミング" for c in range(1, 7)]
    + [f"{c}コース平均スタート順位" for c in range(1, 7)]
    + [f"{c}_レース内順位" for c in REL_COLS]
    + [f"{c}_レース内差" for c in REL_COLS]
)
