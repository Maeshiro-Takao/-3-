"""
保存済み 6艇ランキング + Plackett–Luce 3連単予想モデルを 2025 年データで評価

- モデル: models/3連単予想/lgbm_race_ranker.txt
- データ: 2025 年（レース/選手/気象）
- 出力: NDCG@1/3, 3連単 TOP1/5/10/20, PL Log Loss, 予測結果 CSV, SHAP,
        Optuna 評価指標の比較表（最適化指標比較.csv: NDCG@1最適化 vs PL Log Loss最適化）
"""
from __future__ import annotations

import json

import joblib
import lightgbm as lgb
import pandas as pd

from train_race_ranker import (
    CONFIG_PATH,
    MODEL_DIR,
    PREV_CONFIG_PATH,
    PREV_ENCODER_PATH,
    PREV_MODEL_PATH,
    PREV_TEST_EVAL_PATH,
    RACE_KEY,
    SHAP_SAMPLE_SIZE,
    TEST_OUTPUT_DIR,
    TEST_YEARS,
    TOP_N_LIST,
    compute_pl_log_loss,
    evaluate_model,
    load_model,
    load_race_data,
    prepare_dataset,
    save_shap_importance,
)
from trifecta_training_utils import run_shap_analysis, setup_japanese_font

SHAP_BEESWARM_PNG = TEST_OUTPUT_DIR / "特徴量影響方向.png"
SHAP_WATERFALL_PNG = TEST_OUTPUT_DIR / "特徴量ウォーターフォール.png"
SHAP_IMPORTANCE_PNG = TEST_OUTPUT_DIR / "特徴量重要度.png"
SHAP_IMPORTANCE_CSV = TEST_OUTPUT_DIR / "特徴量重要度.csv"
OPTUNA_METRIC_COMPARISON_CSV = MODEL_DIR / "最適化指標比較.csv"


def load_test_data() -> pd.DataFrame:
    years = list(TEST_YEARS)
    print(f"テストデータ読み込み: {years}年（レース/選手/気象）")
    df = load_race_data(years)
    sizes = df.groupby(RACE_KEY, sort=False)["艇"].transform("size")
    df = df.loc[sizes == 6].copy()
    print(f"  行数: {len(df)} / レース数: {len(df) // 6}")
    return df


def comparison_row(name: str, metric_name: str, best_score, config: dict, test_metrics: dict) -> dict:
    return {
        "モデル": name,
        "最適化指標": metric_name,
        "Optuna Best Score": best_score,
        "Walk Forward NDCG@1": config.get("walk_forward_mean_ndcg_at_1"),
        "Walk Forward NDCG@3": config.get("walk_forward_mean_ndcg_at_3"),
        "2025 NDCG@1": test_metrics.get("ndcg_at_1"),
        "2025 NDCG@3": test_metrics.get("ndcg_at_3"),
        **{f"TOP{n}": test_metrics.get(f"trifecta_top{n}_rate") for n in TOP_N_LIST},
        "Plackett-Luce Log Loss": test_metrics.get("pl_log_loss"),
    }


def save_optuna_metric_comparison(df: pd.DataFrame, new_metrics: dict) -> None:
    """NDCG@1最適化（変更前スナップショット）と PL Log Loss最適化（現行）の比較表を出力"""
    required = [PREV_MODEL_PATH, PREV_ENCODER_PATH, PREV_CONFIG_PATH, PREV_TEST_EVAL_PATH]
    if not all(p.exists() for p in required):
        print("\n  変更前（NDCG@1最適化）のスナップショットが見つからないため、比較表はスキップします。")
        return

    with open(PREV_CONFIG_PATH, encoding="utf-8") as f:
        prev_config = json.load(f)
    prev_test = pd.read_csv(PREV_TEST_EVAL_PATH).iloc[0].to_dict()

    # 変更前のテスト評価には PL Log Loss が無いため、退避モデルで算出する
    prev_model = lgb.Booster(model_file=str(PREV_MODEL_PATH))
    prev_encoders = joblib.load(PREV_ENCODER_PATH)
    prev_features = prev_config.get("features")
    prev_test["pl_log_loss"] = compute_pl_log_loss(
        prev_model, df, prev_encoders, feature_names=prev_features,
    )

    with open(CONFIG_PATH, encoding="utf-8") as f:
        new_config = json.load(f)

    table = pd.DataFrame([
        comparison_row(
            "変更前", "NDCG@1（最大化）",
            prev_config.get("optuna_best_ndcg_at_1"), prev_config, prev_test,
        ),
        comparison_row(
            "変更後", "PL Log Loss（最小化）",
            new_config.get("optuna_best_pl_log_loss"), new_config, new_metrics,
        ),
    ])
    table.to_csv(OPTUNA_METRIC_COMPARISON_CSV, index=False, encoding="UTF-8-sig")

    print("\n=== Optuna 評価指標比較（NDCG@1 vs PL Log Loss） ===")
    print(table.to_string(index=False))
    print(f"  比較CSV: {OPTUNA_METRIC_COMPARISON_CSV}")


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
    run_shap_analysis(
        model,
        x_sample,
        SHAP_BEESWARM_PNG,
        SHAP_WATERFALL_PNG,
        title="6艇ランキング_3連単予想（2025年テスト）",
    )
    save_shap_importance(model, x_sample, SHAP_IMPORTANCE_PNG, SHAP_IMPORTANCE_CSV)

    save_optuna_metric_comparison(df, metrics)

    print("\n保存完了:")
    print(f"  {TEST_OUTPUT_DIR / '評価結果.csv'}")
    print(f"  {TEST_OUTPUT_DIR / '予測結果.csv'}")
    print(f"  {TEST_OUTPUT_DIR / '予測結果_120通り.csv'}")
    print(f"  {SHAP_BEESWARM_PNG}")
    print(f"  {SHAP_WATERFALL_PNG}")
    print(f"  {SHAP_IMPORTANCE_PNG}")
    print(f"  {SHAP_IMPORTANCE_CSV}")
    if OPTUNA_METRIC_COMPARISON_CSV.exists():
        print(f"  {OPTUNA_METRIC_COMPARISON_CSV}")


if __name__ == "__main__":
    main()
