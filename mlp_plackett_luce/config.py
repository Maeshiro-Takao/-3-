from __future__ import annotations

from pathlib import Path

import torch

# ---- パス ----
BASE = Path(__file__).resolve().parent.parent
DATA_DIR = BASE / "学習データ"
RACE_DIR = DATA_DIR / "競争成績データ"
WEATHER_DIR = DATA_DIR / "気象データ"
PLAYER_DIR = DATA_DIR / "選手データ"
MOTOR_DIR = DATA_DIR / "モーターデータ"
BOAT_DIR = DATA_DIR / "ボートデータ"
OUT_DIR = BASE / "models" / "3連単予想_lstm_pl_クレンジング"
SUMMARY_CSV = OUT_DIR / "場別結果.csv"  # 全場の NLL と Top-K をこの1ファイルにまとめる

# ---- データ ----
TRAIN_YEARS = range(2012, 2025)  # 最終年は検証用（Optuna）。選手データは2012年前期から
TEST_YEARS = range(2025, 2026)
VALID_YEAR = max(TRAIN_YEARS)
VALID_LABEL = f"検証{VALID_YEAR}年"
TEST_LABEL = f"テスト{TEST_YEARS[0]}年"
RACE_KEY = "レースID"
MAX_BOATS = 6

# ---- モデル・学習 ----
HISTORY_RUNS = 10  # 同一場・同一選手の過去走数。今回の出走は別に1ステップ追加。
N_TRIALS = 30  # Optuna の試行回数
EPOCHS_RANGE = (2, 12)  # Optuna が探すエポック数。決めた回数を最後まで学習する（Early Stopping なし）
# 過去走の実測値を LSTM に入れるレースの割合。0: 入れない / 0.001: 1000レースに1回 / 1: 毎回
OBSERVED_RATE = 1.0
# 入れる実測値の種類。レース後に決まる値なので、過去走のステップだけに入る（今回の分は 0）。
OBSERVED_FEATURES = ["着順", "進入", "ST", "決まり手"]
TOP_N = [1, 2, 3, 5, 10]
# M1 での実測（1エポック、びわこ）: 小さい設定は cpu 6秒 / mps 8秒、大きい設定は cpu 32秒 / mps 21秒。
# 全体では mps の方が速いので mps を優先。"cpu" と書けば CPU で動く。
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

# ---- 特徴量 ----
# 入力に使わない列:
#   レースID（識別子）、レース場ID（場別モデルでは一定）、選手名・名前カナ（選手登録番号と同じ選手）、
#   年号・生年月日（年齢と重複）、適用年・適用期・算出期間自・算出期間至（開催日と重複）、
#   各コースのK0・K1回数（全選手で常に0。欠場はコースなしK0・K1回数に入る）
COURSES = range(1, 7)
ACCIDENTS = ["F", "L0", "L1", "S0", "S1", "S2"]

PLAYER_CAT_COLS = ["級", "前期級", "前々期級", "前々々期級", "支部", "出身地", "性別"]
PLAYER_NUM_COLS = (
    ["年齢", "体重", "養成期", "勝率", "複勝率", "1着回数", "2着回数", "出走回数",
     "優出回数", "優勝回数", "平均スタートタイミング", "前期能力指数", "今期能力指数"]
    + [f"{c}コース{name}" for c in COURSES
       for name in ("進入回数", "複勝率", "平均スタートタイミング", "平均スタート順位")]
    + [f"{c}コース{name}回数" for c in COURSES
       for name in (*(f"{p}着" for p in range(1, 7)), *ACCIDENTS)]
    + [f"コースなし{code}回数" for code in ("L0", "L1", "K0", "K1")]
)

# カテゴリ（Embedding）
CAT_COLS = ["選手登録番号", "モーター番号", "ボート番号", "艇番", *PLAYER_CAT_COLS, "天候", "風向"]

REL_COLS = [
    "展示タイム", "勝率", "複勝率", "今期能力指数", "前期能力指数", "平均スタートタイミング",
    "モーター2連対率", "モーター3連対率", "ボート2連対率", "ボート3連対率",
    *[f"{c}コース複勝率" for c in COURSES],
]

NUM_COLS = (
    ["開催経過日", "レース数", "展示タイム", "風速", "波高", "選手データあり",
     "モーター出走回数", "モーター2連対率", "モーター3連対率", "モーター履歴あり",
     "ボート出走回数", "ボート2連対率", "ボート3連対率", "ボート履歴あり"]
    + PLAYER_NUM_COLS
    + [f"{c}_レース内順位" for c in REL_COLS]
    + [f"{c}_レース内差" for c in REL_COLS]
)


def list_venues() -> list[str]:
    return sorted(p.stem for p in RACE_DIR.glob("*.csv"))


def venue_out_dir(venue: str) -> Path:
    return OUT_DIR / venue
