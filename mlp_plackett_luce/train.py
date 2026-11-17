#!/usr/bin/env python3
"""MLP + Plackett-Luce を場ごとに学習する（場のデータを混ぜない）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import (  # noqa: E402
    AUX_BOAT1_WEIGHT,
    TEST_YEARS,
    TRAIN_YEARS,
    list_venues,
    venue_out_dir,
    venue_test_dir,
    venue_train_dir,
)
from dataset import build_feature_store, load_years, prepare  # noqa: E402
from trainer import (  # noqa: E402
    evaluate_trifecta,
    export_all_probs,
    fit_model,
    optuna_search,
    save_artifacts,
    to_jsonable,
)


def parse_args():
    p = argparse.ArgumentParser(description="Train MLP+Plackett-Luce per venue")
    p.add_argument("--venue", action="append", default=[], help="場名。未指定なら全場")
    p.add_argument("--n-trials", type=int, default=8)
    p.add_argument("--max-epochs", type=int, default=50)
    p.add_argument("--optuna-epochs", type=int, default=12)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--skip-optuna", action="store_true")
    p.add_argument("--export-probs", action="store_true")
    p.add_argument("--params-json", type=str, default="")
    return p.parse_args()


def default_params() -> dict:
    return {
        "lr": 1e-3,
        "batch_size": 64,
        "n_layers": 2,
        "hidden_dim": 64,
        "dropout": 0.1,
        "emb_dim": 8,
        "weight_decay": 1e-4,
        "activation": "relu",
        "scheduler": "cosine",
        "aux_boat1_weight": AUX_BOAT1_WEIGHT,
    }


def train_venue(venue: str, args) -> None:
    out_dir = venue_out_dir(venue)
    train_dir = venue_train_dir(venue)
    test_dir = venue_test_dir(venue)
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n======== {venue} ========")
    raw = load_years(TRAIN_YEARS, venue)
    if raw.empty:
        print(f"  skip: 学習データなし")
        return
    df = prepare(raw)
    n_races = df.groupby(["開催日", "日目", "レース"]).ngroups
    print(f"  rows={len(df):,}  races={n_races:,}")

    enc, means, stds = build_feature_store(df)
    valid_year = max(TRAIN_YEARS)
    train_hpo = df[df["__year"] < valid_year]
    valid_hpo = df[df["__year"] == valid_year]

    if args.params_json:
        with open(args.params_json, encoding="utf-8") as f:
            best_params = json.load(f)
        print(f"  params from {args.params_json}")
    elif args.skip_optuna or len(valid_hpo) == 0 or len(train_hpo) == 0:
        best_params = default_params()
        print("  default params")
    else:
        print(f"  [Optuna] n_trials={args.n_trials}")
        best_params, study = optuna_search(
            train_hpo, valid_hpo, enc, means, stds,
            n_trials=args.n_trials,
            max_epochs=args.optuna_epochs,
            patience=min(5, args.patience),
        )
        study.trials_dataframe().to_csv(train_dir / "optuna_trials.csv", index=False)
        print(f"  Best params: {best_params}  best_nll={study.best_value:.4f}")

    with open(out_dir / "optuna_best_params.json", "w", encoding="utf-8") as f:
        json.dump(to_jsonable(best_params), f, ensure_ascii=False, indent=2)

    train_df = train_hpo if len(valid_hpo) else df
    valid_df = valid_hpo if len(valid_hpo) else None
    print(f"  [Final] train={TRAIN_YEARS.start}-{valid_year - 1}  valid={valid_year}  early_stop={valid_df is not None}")
    model, info = fit_model(
        train_df, valid_df, enc, means, stds, best_params,
        max_epochs=args.max_epochs, patience=args.patience,
        scheduler_type=best_params.get("scheduler", "cosine"),
    )
    eval_df = valid_df if valid_df is not None else train_df
    metrics, summary = evaluate_trifecta(
        model, eval_df, enc, means, stds, int(best_params["batch_size"])
    )
    summary.to_csv(train_dir / "評価結果.csv", index=False)
    pd.DataFrame([{"場": venue, **metrics}]).to_csv(
        train_dir / "最終学習メトリクス.csv", index=False
    )
    print(json.dumps(to_jsonable({"場": venue, **metrics}), ensure_ascii=False, indent=2))

    save_artifacts(
        out_dir, model, enc, means, stds, best_params,
        extra={
            "venue": venue,
            "final_train_metrics": metrics,
            "fit_info": {"best_valid_nll": info["best_valid_nll"]},
        },
    )
    if args.export_probs:
        export_all_probs(
            model, df, enc, means, stds,
            train_dir / "予測結果_nP3.csv",
            batch_size=int(best_params["batch_size"]),
        )

    test_raw = load_years(TEST_YEARS, venue)
    if not test_raw.empty:
        test_df = prepare(test_raw)
        test_metrics, test_summary = evaluate_trifecta(
            model, test_df, enc, means, stds, int(best_params["batch_size"])
        )
        test_summary.to_csv(test_dir / "評価結果.csv", index=False)
        pd.DataFrame([{"場": venue, **test_metrics}]).to_csv(
            test_dir / "テストメトリクス.csv", index=False
        )
        export_all_probs(
            model, test_df, enc, means, stds,
            test_dir / "予測結果_nP3.csv",
            batch_size=int(best_params["batch_size"]),
        )
        print("  [Test 2025]", json.dumps(to_jsonable(test_metrics), ensure_ascii=False))
    print(f"  Saved → {out_dir}")


def main():
    args = parse_args()
    venues = args.venue or list_venues()
    print("場別学習:", " ".join(venues))
    for venue in venues:
        train_venue(venue, args)


if __name__ == "__main__":
    main()
