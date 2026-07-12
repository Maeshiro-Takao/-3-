"""
1レース6艇 CatBoost Ranker + Plackett–Luce 3連単予想

LightGBM 版（lgbm_ranker_baseline/train_race_ranker.py）のモデル部分だけを
CatBoostRanker に置き換えたもの。LightGBM 版のコードは変更せずそのまま残し、
以下はすべて LightGBM 版の関数を再利用して完全同条件にする:
  データ読込 / 特徴量生成 / 欠損処理 / エンコーダ / カテゴリ処理 / 重み付け /
  Walk Forward 分割 / Plackett–Luce / 評価関数 / CSV出力

- 学習データ: 2014〜2024年 / 最終テスト: 2025年（test_catboost_ranker.py）
- Optuna: 75 trials, Plackett–Luce Log Loss 最小化（LightGBM 版と同じ基準）
- 損失関数: YetiRank と QuerySoftMax を Optuna が横断探索し、良い方を採用
- 保存先: models/3連単予想_catboost/（LightGBM 版とは完全分離）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
# LightGBM版一式を最優先で import する
sys.path.insert(0, str(BASE_DIR / "lgbm_ranker_baseline"))

import joblib
import matplotlib

matplotlib.use("Agg")
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostRanker, Pool

from train_race_ranker import (
    EARLY_STOPPING_ROUNDS,
    MIN_BOOST_ROUND,
    N_TRIALS,
    RACE_KEY,
    SHAP_SAMPLE_SIZE,
    TOP_N_LIST,
    TRAIN_YEARS,
    TEST_YEARS,
    build_walk_forward_folds,
    compute_pl_log_loss,
    evaluate_model,
    load_race_data,
    load_training_data,
    plot_learning_curves,
    prepare_dataset,
    subset_years,
)
from trifecta_training_utils import (
    RECENCY_HALF_LIFE_YEARS,
    get_calendar_years,
    setup_japanese_font,
)

# ---------------------------------------------------------------------------
# パス・定数（LightGBM版と同名の出力を models/3連単予想_catboost/ に保存）
# ---------------------------------------------------------------------------
MODEL_DIR = BASE_DIR / "models" / "3連単予想_catboost"
OUTPUT_DIR = MODEL_DIR / "学習"
TEST_OUTPUT_DIR = MODEL_DIR / "テスト"

MODEL_PATH = MODEL_DIR / "catboost_race_ranker.cbm"
ENCODER_PATH = MODEL_DIR / "race_ranker_encoders.pkl"
CONFIG_PATH = MODEL_DIR / "race_ranker_config.json"
WALK_FORWARD_CSV_PATH = OUTPUT_DIR / "WalkForward評価.csv"
WALK_FORWARD_SUMMARY_CSV_PATH = OUTPUT_DIR / "WalkForward結果まとめ.csv"
LEARNING_CURVE_PNG = OUTPUT_DIR / "学習曲線.png"

NDCG1_METRIC = "NDCG:top=1;type=Exp"
NDCG3_METRIC = "NDCG:top=3;type=Exp"
# LightGBM の ndcg（ゲイン 2^rel - 1）と同じ定義の NDCG を CatBoost 側でも使う
METRIC_NAME_MAP = {NDCG1_METRIC: "ndcg@1", NDCG3_METRIC: "ndcg@3"}

BASE_CB_PARAMS = {
    "eval_metric": NDCG1_METRIC,
    "custom_metric": [NDCG3_METRIC],
    "random_seed": 42,
    "verbose": False,
    "allow_writing_files": False,
}

# 比較する損失関数（Optuna が両方を探索し、PL Log Loss が小さい方を採用）
LOSS_FUNCTIONS = ["YetiRank", "QuerySoftMax"]


# ---------------------------------------------------------------------------
# CatBoost 用データ・学習（前処理は LightGBM 版の prepare_dataset を使用）
# ---------------------------------------------------------------------------
def build_cb_pool(df: pd.DataFrame, encoders: dict, *, fit_encoders: bool) -> tuple[Pool, dict]:
    """prepare_dataset（LightGBM版と同一の特徴量・欠損・エンコード・重み）から Pool を構築"""
    x, y, groups, encoders, weights = prepare_dataset(df, encoders, fit_encoders=fit_encoders)
    group_id = np.repeat(np.arange(len(groups)), 6)
    pool = Pool(data=x, label=y.to_numpy(), group_id=group_id, group_weight=weights)
    return pool, encoders


def fit_ranker(params: dict, train_pool: Pool, valid_pool: Pool | None = None) -> CatBoostRanker:
    model = CatBoostRanker(**params)
    if valid_pool is not None:
        model.fit(train_pool, eval_set=valid_pool, early_stopping_rounds=EARLY_STOPPING_ROUNDS)
    else:
        model.fit(train_pool)
    return model


def best_valid_scores(model: CatBoostRanker) -> dict[str, float]:
    """検証曲線から最良イテレーション時点の各指標を取得（YetiRank では get_best_score が空のため）"""
    evals = model.get_evals_result()["validation"]
    best_iter = model.get_best_iteration()
    idx = best_iter if best_iter is not None else -1
    return {name: float(values[idx]) for name, values in evals.items()}


def to_lgb_style_evals(evals_result: dict) -> dict:
    """CatBoost の evals_result を plot_learning_curves が読める形式へ変換"""
    out: dict = {}
    for split, name in (("learn", "train"), ("validation", "valid")):
        metrics = evals_result.get(split, {})
        out[name] = {METRIC_NAME_MAP.get(k, k): v for k, v in metrics.items()}
    return out


# ---------------------------------------------------------------------------
# SHAP（CatBoost は Pool 経由で SHAP 値を計算し、LightGBM版と同形式で出力）
# ---------------------------------------------------------------------------
def compute_shap_values(model: CatBoostRanker, x_sample: pd.DataFrame) -> tuple[np.ndarray, float]:
    raw = model.get_feature_importance(
        Pool(data=x_sample, group_id=np.zeros(len(x_sample), dtype=int)),
        type="ShapValues",
    )
    return raw[:, :-1], float(raw[0, -1])  # SHAP行列と期待値


def run_catboost_shap(model: CatBoostRanker, x_sample: pd.DataFrame, title: str, output_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import shap

    shap_values, base_value = compute_shap_values(model, x_sample)
    feature_names = [str(c) for c in x_sample.columns]

    beeswarm_png = output_dir / "特徴量影響方向.png"
    waterfall_png = output_dir / "特徴量ウォーターフォール.png"
    importance_png = output_dir / "特徴量重要度.png"
    importance_csv = output_dir / "特徴量重要度.csv"

    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, x_sample, feature_names=feature_names, show=False)
    if title:
        plt.title(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(beeswarm_png, dpi=150, bbox_inches="tight")
    plt.close()

    sample_idx = min(len(x_sample) // 2, len(x_sample) - 1)
    explanation = shap.Explanation(
        values=shap_values[sample_idx],
        base_values=base_value,
        data=x_sample.iloc[sample_idx].values,
        feature_names=feature_names,
    )
    shap.plots.waterfall(explanation, show=False, max_display=15)
    plt.gcf().savefig(waterfall_png, dpi=150, bbox_inches="tight")
    plt.close()

    importance = pd.DataFrame(
        {"特徴量": feature_names, "平均絶対SHAP": np.abs(shap_values).mean(axis=0)}
    ).sort_values("平均絶対SHAP", ascending=False)
    importance.to_csv(importance_csv, index=False, encoding="UTF-8-sig")

    top = importance.head(25)
    plt.figure(figsize=(10, 8))
    plt.barh(top["特徴量"][::-1], top["平均絶対SHAP"][::-1])
    plt.xlabel("平均 |SHAP|")
    plt.title("特徴量重要度（SHAP）")
    plt.tight_layout()
    plt.savefig(importance_png, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"  SHAP Beeswarm: {beeswarm_png}")
    print(f"  SHAP Waterfall: {waterfall_png}")
    print(f"  SHAP重要度: {importance_png}")
    print(f"  SHAP重要度CSV: {importance_csv}")


# ---------------------------------------------------------------------------
# Optuna（PL Log Loss 最小化・LightGBM版と同じ基準）
# ---------------------------------------------------------------------------
def suggest_cb_params(trial: optuna.Trial) -> dict:
    """iterations は大きめに取り、Early Stopping で最適イテレーションを決める"""
    params = {
        **BASE_CB_PARAMS,
        "loss_function": trial.suggest_categorical("loss_function", LOSS_FUNCTIONS),
        "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.05, log=True),
        "depth": trial.suggest_int("depth", 4, 8),
        "iterations": trial.suggest_int("iterations", 500, 3000),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 3.0, 50.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.0, 2.0),
        "border_count": trial.suggest_int("border_count", 64, 255),
        "leaf_estimation_iterations": trial.suggest_int("leaf_estimation_iterations", 1, 20),
        "bootstrap_type": trial.suggest_categorical("bootstrap_type", ["Bayesian", "Bernoulli", "MVS"]),
    }
    if params["bootstrap_type"] == "Bayesian":
        params["bagging_temperature"] = trial.suggest_float("bagging_temperature", 0.0, 5.0)
    elif params["bootstrap_type"] == "Bernoulli":
        params["subsample"] = trial.suggest_float("subsample", 0.5, 1.0)
    return params


def run_optuna(train_df: pd.DataFrame, valid_df: pd.DataFrame) -> optuna.Study:
    """最終年ホールドアウトで Optuna（Plackett–Luce Log Loss 最小化）

    CatBoost の学習（早期打ち切り = NDCG@1）は通常どおり行い、
    モデル選択のみ検証データの PL Log Loss が最小の trial を採用する。
    """
    train_pool, encoders = build_cb_pool(train_df, {}, fit_encoders=True)
    valid_pool, _ = build_cb_pool(valid_df, encoders, fit_encoders=False)

    def objective(trial: optuna.Trial) -> float:
        model = fit_ranker(suggest_cb_params(trial), train_pool, valid_pool)
        return compute_pl_log_loss(model, valid_df, encoders)

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=N_TRIALS)
    return study


def build_cb_params(best_params: dict) -> dict:
    """Optuna の best_params（条件付きパラメータ含む）をそのまま反映"""
    return {**BASE_CB_PARAMS, **best_params}


def loss_function_best_scores(study: optuna.Study) -> dict[str, float]:
    """損失関数ごとの Optuna ベスト PL Log Loss（小さいほど良い）"""
    best: dict[str, float] = {}
    for t in study.trials:
        lf = t.params.get("loss_function")
        if lf is not None and t.value is not None:
            best[lf] = min(best.get(lf, float("inf")), t.value)
    return best


# ---------------------------------------------------------------------------
# Walk Forward / 学習
# ---------------------------------------------------------------------------
def run_walk_forward(
    df: pd.DataFrame,
    folds: list[tuple[list[int], int]],
    cb_params: dict,
) -> tuple[list[dict], list[tuple[str, dict]], list[int]]:
    fold_metrics: list[dict] = []
    fold_curves: list[tuple[str, dict]] = []
    best_iters: list[int] = []

    print("\nWalk Forward 評価（OOS）")
    for train_years, valid_year in folds:
        label = f"学習{train_years[0]}-{train_years[-1]}→検証{valid_year}"
        train_pool, encoders = build_cb_pool(subset_years(df, train_years), {}, fit_encoders=True)
        valid_pool, _ = build_cb_pool(subset_years(df, [valid_year]), encoders, fit_encoders=False)

        model = fit_ranker(cb_params, train_pool, valid_pool)
        best_iter = model.get_best_iteration() or cb_params["iterations"]
        best_iters.append(best_iter)
        fold_curves.append((label, to_lgb_style_evals(model.get_evals_result())))

        print(f"\n  {label}  iteration={best_iter}")
        best_scores = best_valid_scores(model)
        metrics = {
            "label": label,
            "valid_year": valid_year,
            "train_years": f"{train_years[0]}-{train_years[-1]}",
            "best_iteration": best_iter,
            "ndcg_at_1": float(best_scores[NDCG1_METRIC]),
            "ndcg_at_3": float(best_scores[NDCG3_METRIC]),
        }
        print(f"    NDCG@1: {metrics['ndcg_at_1']:.6f}")
        print(f"    NDCG@3: {metrics['ndcg_at_3']:.6f}")
        fold_metrics.append(metrics)

    return fold_metrics, fold_curves, best_iters


def train_model(df: pd.DataFrame) -> tuple[CatBoostRanker, dict, dict]:
    years = get_calendar_years(df)
    folds = build_walk_forward_folds(df)
    optuna_train_years = years[:-1]
    optuna_valid_year = years[-1]

    print("  Walk Forward 分割（評価用）:")
    for train_years, valid_year in folds:
        print(f"    学習 {train_years[0]}-{train_years[-1]} → 検証 {valid_year}")
    print(f"  Optuna 検証: 学習 {optuna_train_years[0]}-{optuna_train_years[-1]} → 検証 {optuna_valid_year}")
    print(f"  重み付け: 半減期 {RECENCY_HALF_LIFE_YEARS} 年")

    print(f"\n  Optuna 開始（{N_TRIALS} trials, PL Log Loss 最小化）...")
    study = run_optuna(subset_years(df, optuna_train_years), subset_years(df, [optuna_valid_year]))
    print(f"  Best PL Log Loss: {study.best_value:.6f}")

    lf_scores = loss_function_best_scores(study)
    print("  損失関数比較（Optuna ベスト PL Log Loss）:")
    for lf in LOSS_FUNCTIONS:
        mark = " ← 採用" if lf == study.best_params.get("loss_function") else ""
        score = lf_scores.get(lf)
        print(f"    {lf}: {'未探索' if score is None else f'{score:.6f}'}{mark}")

    cb_params = build_cb_params(study.best_params)
    fold_metrics, fold_curves, best_iters = run_walk_forward(df, folds, cb_params)
    plot_learning_curves(fold_curves, LEARNING_CURVE_PNG)

    final_iter = max(int(np.median(best_iters)), MIN_BOOST_ROUND)
    print(f"\n  最終学習: {final_iter} iterations（WF best_iteration 中央値）")

    full_pool, encoders = build_cb_pool(df, {}, fit_encoders=True)
    final_model = fit_ranker({**cb_params, "iterations": final_iter}, full_pool)

    summary = {
        "model": "6艇ランキング_3連単予想_CatBoost",
        "pipeline": "CatBoost Ranker → Plackett–Luce",
        "train_years": list(TRAIN_YEARS),
        "n_races": len(df) // 6,
        "optuna_valid_year": optuna_valid_year,
        "optuna_metric": "Plackett-Luce Log Loss（最小化）",
        "optuna_best_pl_log_loss": study.best_value,
        "loss_function_best_scores": lf_scores,
        "selected_loss_function": study.best_params.get("loss_function"),
        "walk_forward_folds": [
            {"train_years": f"{ty[0]}-{ty[-1]}", "valid_year": vy} for ty, vy in folds
        ],
        "walk_forward_fold_metrics": fold_metrics,
        "walk_forward_mean_ndcg_at_1": float(np.mean([m["ndcg_at_1"] for m in fold_metrics])),
        "walk_forward_mean_ndcg_at_3": float(np.mean([m["ndcg_at_3"] for m in fold_metrics])),
        "best_params": study.best_params,
        "n_trials": N_TRIALS,
        "iterations": final_iter,
        "top_n_list": TOP_N_LIST,
        "params": {k: v for k, v in cb_params.items() if k != "custom_metric"},
    }
    return final_model, encoders, summary


def load_model() -> tuple[CatBoostRanker, dict, list[str] | None]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"モデルが見つかりません: {MODEL_PATH}\n先に train_catboost_ranker.py を実行してください。"
        )
    if not ENCODER_PATH.exists():
        raise FileNotFoundError(f"エンコーダが見つかりません: {ENCODER_PATH}")
    model = CatBoostRanker()
    model.load_model(str(MODEL_PATH))
    features = None
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, encoding="utf-8") as f:
            features = json.load(f).get("features")
    return model, joblib.load(ENCODER_PATH), features


def main() -> None:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    font = setup_japanese_font()
    if font:
        print(f"日本語フォント: {font}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_training_data()
    dates = pd.to_datetime(df["開催日"])
    print(f"  期間: {dates.min().date()} 〜 {dates.max().date()}")

    model, encoders, summary = train_model(df)

    pd.DataFrame(summary["walk_forward_fold_metrics"]).to_csv(
        WALK_FORWARD_CSV_PATH, index=False, encoding="UTF-8-sig",
    )
    print(f"\n  Walk Forward CSV: {WALK_FORWARD_CSV_PATH}")
    print(f"  平均 NDCG@1: {summary['walk_forward_mean_ndcg_at_1']:.6f}")
    print(f"  平均 NDCG@3: {summary['walk_forward_mean_ndcg_at_3']:.6f}")

    # Walk Forward（OOS）の結果だけをまとめたCSV（フォールド別 + 平均）
    wf_summary = pd.DataFrame(summary["walk_forward_fold_metrics"])[
        ["label", "valid_year", "ndcg_at_1", "ndcg_at_3"]
    ].rename(columns={"label": "フォールド", "valid_year": "検証年", "ndcg_at_1": "NDCG@1", "ndcg_at_3": "NDCG@3"})
    wf_summary.loc[len(wf_summary)] = [
        "平均", "-",
        summary["walk_forward_mean_ndcg_at_1"],
        summary["walk_forward_mean_ndcg_at_3"],
    ]
    wf_summary.to_csv(WALK_FORWARD_SUMMARY_CSV_PATH, index=False, encoding="UTF-8-sig")
    print(f"  Walk Forward 結果まとめCSV: {WALK_FORWARD_SUMMARY_CSV_PATH}")

    valid_year = summary["optuna_valid_year"]
    evaluate_model(
        model,
        subset_years(df, [valid_year]),
        encoders,
        f"検証{valid_year}",
        output_dir=OUTPUT_DIR,
    )

    print("\nSHAP分析")
    x, _, _, _, _ = prepare_dataset(df, encoders, fit_encoders=False)
    x_sample = x.sample(min(SHAP_SAMPLE_SIZE, len(x)), random_state=42)
    run_catboost_shap(model, x_sample, "6艇ランキング_3連単予想_CatBoost", OUTPUT_DIR)

    model.save_model(str(MODEL_PATH))
    joblib.dump(encoders, ENCODER_PATH)
    summary["features"] = list(x.columns)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n保存完了:")
    print(f"  {MODEL_PATH}")
    print(f"  {ENCODER_PATH}")
    print(f"  {CONFIG_PATH}")
    print(f"  {WALK_FORWARD_CSV_PATH}")
    print(f"  {WALK_FORWARD_SUMMARY_CSV_PATH}")
    print(f"  {LEARNING_CURVE_PNG}")
    print(f"  {OUTPUT_DIR / '評価結果.csv'}")
    print(f"  {OUTPUT_DIR / '予測結果.csv'}")
    print(f"  {OUTPUT_DIR / '予測結果_120通り.csv'}")


if __name__ == "__main__":
    main()
