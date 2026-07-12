"""
保存済み CatBoost Ranker + Plackett–Luce 3連単予想モデルを 2025 年データで評価

- モデル: models/3連単予想_catboost/catboost_race_ranker.cbm
- データ: 2025 年（レース/選手/気象）
- 出力: NDCG@1/3, 3連単 TOP1/5/10/20, PL Log Loss, 予測結果 CSV, SHAP,
        LightGBM版との比較表（モデル比較.csv）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# LightGBM版一式を最優先で import する
sys.path.insert(0, str(Path(__file__).resolve().parent / "lgbm_ranker_baseline"))

import pandas as pd

from train_catboost_ranker import (
    CONFIG_PATH,
    MODEL_DIR,
    TEST_OUTPUT_DIR,
    load_model,
    run_catboost_shap,
)
from train_race_ranker import (
    CONFIG_PATH as LGBM_CONFIG_PATH,
    MODEL_DIR as LGBM_MODEL_DIR,
    RACE_KEY,
    SHAP_SAMPLE_SIZE,
    TEST_YEARS,
    TOP_N_LIST,
    evaluate_model,
    load_race_data,
    prepare_dataset,
)
from trifecta_training_utils import setup_japanese_font

COMPARISON_CSV = MODEL_DIR / "モデル比較.csv"
LGBM_TEST_EVAL_CSV = LGBM_MODEL_DIR / "テスト" / "評価結果.csv"


def load_test_data() -> pd.DataFrame:
    years = list(TEST_YEARS)
    print(f"テストデータ読み込み: {years}年（レース/選手/気象）")
    df = load_race_data(years)
    sizes = df.groupby(RACE_KEY, sort=False)["艇"].transform("size")
    df = df.loc[sizes == 6].copy()
    print(f"  行数: {len(df)} / レース数: {len(df) // 6}")
    return df


def summary_row(name: str, config: dict, test_metrics: dict | None) -> dict:
    """比較表の1行（Optuna / Walk Forward は学習時 config、2025 はテスト評価から）"""
    test_metrics = test_metrics or {}
    return {
        "モデル": name,
        "最適化指標": config.get("optuna_metric", "NDCG@1（最大化）"),
        "Optuna Best Score": config.get("optuna_best_pl_log_loss", config.get("optuna_best_ndcg_at_1")),
        "Walk Forward NDCG@1": config.get("walk_forward_mean_ndcg_at_1"),
        "Walk Forward NDCG@3": config.get("walk_forward_mean_ndcg_at_3"),
        "2025 NDCG@1": test_metrics.get("ndcg_at_1"),
        "2025 NDCG@3": test_metrics.get("ndcg_at_3"),
        **{f"TOP{n}": test_metrics.get(f"trifecta_top{n}_rate") for n in TOP_N_LIST},
        "Plackett-Luce Log Loss": test_metrics.get("pl_log_loss"),
    }


def load_lgbm_results() -> tuple[dict, dict | None]:
    """LightGBM版の学習時 config と 2025 テスト評価結果を読み込む"""
    if not LGBM_CONFIG_PATH.exists():
        print(f"  注意: LightGBM版 config が見つかりません: {LGBM_CONFIG_PATH}")
        return {}, None
    with open(LGBM_CONFIG_PATH, encoding="utf-8") as f:
        config = json.load(f)

    test_metrics = None
    if LGBM_TEST_EVAL_CSV.exists():
        test_metrics = pd.read_csv(LGBM_TEST_EVAL_CSV).iloc[0].to_dict()
    else:
        print(f"  注意: LightGBM版 2025 評価が見つかりません: {LGBM_TEST_EVAL_CSV}")
        print("  （lgbm_ranker_baseline/test_race_ranker.py を実行すると比較表に反映されます）")
    return config, test_metrics


def save_comparison(cb_metrics: dict) -> None:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        cb_config = json.load(f)
    lgbm_config, lgbm_test = load_lgbm_results()

    table = pd.DataFrame([
        summary_row("LightGBM Ranker", lgbm_config, lgbm_test),
        summary_row("CatBoost Ranker", cb_config, cb_metrics),
    ])
    table.to_csv(COMPARISON_CSV, index=False, encoding="UTF-8-sig")

    print("\n=== LightGBM vs CatBoost 比較 ===")
    print(table.to_string(index=False))
    print(f"  比較CSV: {COMPARISON_CSV}")


def main() -> None:
    font = setup_japanese_font()
    if font:
        print(f"日本語フォント: {font}")

    TEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model, encoders, features = load_model()
    df = load_test_data()
    metrics, _, _ = evaluate_model(
        model,
        df,
        encoders,
        "2025年テスト",
        feature_names=features,
        output_dir=TEST_OUTPUT_DIR,
    )

    print("\nSHAP分析（2025年テストデータ）")
    x, _, _, _, _ = prepare_dataset(df, encoders, fit_encoders=False, feature_names=features)
    x_sample = x.sample(min(SHAP_SAMPLE_SIZE, len(x)), random_state=42)
    run_catboost_shap(model, x_sample, "6艇ランキング_3連単予想_CatBoost（2025年テスト）", TEST_OUTPUT_DIR)

    save_comparison(metrics)

    print("\n保存完了:")
    print(f"  {TEST_OUTPUT_DIR / '評価結果.csv'}")
    print(f"  {TEST_OUTPUT_DIR / '予測結果.csv'}")
    print(f"  {TEST_OUTPUT_DIR / '予測結果_120通り.csv'}")
    print(f"  {TEST_OUTPUT_DIR / '特徴量影響方向.png'}")
    print(f"  {TEST_OUTPUT_DIR / '特徴量ウォーターフォール.png'}")
    print(f"  {TEST_OUTPUT_DIR / '特徴量重要度.png'}")
    print(f"  {TEST_OUTPUT_DIR / '特徴量重要度.csv'}")
    print(f"  {COMPARISON_CSV}")


if __name__ == "__main__":
    main()
