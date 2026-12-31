from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (  # noqa: E402
    CAT_COLS, N_TRIALS, NUM_COLS, OBSERVED_FEATURES, OBSERVED_RATE, TRAIN_YEARS, VALID_LABEL,
    VALID_YEAR, list_venues, venue_out_dir,
)
from dataset import RaceData, build_feature_store, load_years, prepare  # noqa: E402
from trainer import (  # noqa: E402
    export_probs, fit_model, format_metrics, optuna_search, print_summary, save_model,
    save_summary,
)


def parse_args():
    p = argparse.ArgumentParser(description="Train LSTM+Plackett-Luce per venue")
    p.add_argument("--venue", action="append", default=[], help="場名。未指定なら全場")
    p.add_argument("--n-trials", type=int, default=N_TRIALS)
    p.add_argument("--observed-rate", type=float, default=OBSERVED_RATE,
                   help="過去走の結果を入力するレースの割合（0〜1）")
    p.add_argument("--skip-optuna", action="store_true")
    p.add_argument("--export-probs", action="store_true")
    p.add_argument("--params-json", type=str, default="")
    p.add_argument("--resume", action="store_true", help="今の特徴量で学習済みの場は飛ばす")
    return p.parse_args()


def default_params() -> dict:
    return {
        "epochs": 4,
        "lr": 1e-3,
        "batch_size": 64,
        "n_layers": 2,
        "hidden_dim": 64,
        "dropout": 0.1,
        "emb_dim": 8,
        "weight_decay": 1e-4,
        "activation": "relu",
        "scheduler": "cosine",
    }


def choose_params(args, train: RaceData, valid: RaceData, enc: dict, train_dir: Path) -> dict:
    fixed = {"observed_rate": args.observed_rate, "observed_features": OBSERVED_FEATURES}
    if args.params_json:
        print(f"  params from {args.params_json}")
        params = json.loads(Path(args.params_json).read_text(encoding="utf-8"))
        return {**default_params(), **params, **fixed}
    if args.skip_optuna:
        print("  default params")
        return {**default_params(), **fixed}
    print(f"  [Optuna] n_trials={args.n_trials}")
    params, study = optuna_search(train, valid, enc, args.n_trials, fixed)
    study.trials_dataframe().to_csv(train_dir / "optuna_trials.csv", index=False)
    print(f"  Best params: {params}")
    return params


def already_trained(venue: str) -> bool:
    path = venue_out_dir(venue) / "lstm_pl_config.json"
    if not path.exists() or not (venue_out_dir(venue) / "lstm_pl_model.pt").exists():
        return False
    cfg = json.loads(path.read_text(encoding="utf-8"))
    return cfg.get("cat_cols") == CAT_COLS and cfg.get("num_cols") == NUM_COLS


def train_venue(venue: str, args) -> None:
    print(f"\n======== {venue} ========")
    if args.resume and already_trained(venue):
        print("  skip: 学習済み")
        return
    start = time.monotonic()
    raw = load_years(TRAIN_YEARS, venue)
    if raw.empty:
        print("  skip: 学習データなし")
        return
    df = prepare(raw)
    train_df, valid_df = df[df["__year"] < VALID_YEAR], df[df["__year"] == VALID_YEAR]
    if train_df.empty or valid_df.empty:
        print(f"  skip: {VALID_YEAR}年より前の学習データ、または{VALID_YEAR}年の検証データなし")
        return

    enc, means, stds = build_feature_store(df)
    train = RaceData(train_df, enc, means, stds)
    valid = RaceData(valid_df, enc, means, stds, history=train_df)
    print(f"  学習 {TRAIN_YEARS.start}-{VALID_YEAR - 1}年: {len(train):,}レース  "
          f"検証 {VALID_YEAR}年: {len(valid):,}レース")

    out_dir = venue_out_dir(venue)
    train_dir = out_dir / "学習"
    train_dir.mkdir(parents=True, exist_ok=True)
    params = choose_params(args, train, valid, enc, train_dir)
    (out_dir / "optuna_best_params.json").write_text(
        json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("  [Final]")
    model, history = fit_model(train, valid, enc, params)
    metrics = history[-1]
    save_model(venue, model, enc, means, stds, params, {"history": history})
    save_summary(VALID_LABEL, venue, metrics)
    if args.export_probs:
        export_probs(model, RaceData(df, enc, means, stds), params["observed_rate"] > 0,
                     train_dir / "予測結果_nP3.csv")
    print(f"  {venue} {VALID_LABEL}: {format_metrics(metrics)}  ({(time.monotonic() - start) / 60:.1f}分)")
    print(f"  Saved → {out_dir}")


def main():
    args = parse_args()
    venues = args.venue or list_venues()
    print("場別学習:", " ".join(venues))
    for venue in venues:
        train_venue(venue, args)
    print_summary()


if __name__ == "__main__":
    main()
