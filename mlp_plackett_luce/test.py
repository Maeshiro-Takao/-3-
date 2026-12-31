from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import TEST_LABEL, TEST_YEARS, TRAIN_YEARS, list_venues, venue_out_dir  # noqa: E402
from dataset import RaceData, load_years, prepare  # noqa: E402
from trainer import (  # noqa: E402
    MODEL_FILE, evaluate, export_probs, format_metrics, load_model, print_summary, save_summary,
)


def parse_args():
    p = argparse.ArgumentParser(description="Test LSTM+Plackett-Luce per venue")
    p.add_argument("--venue", action="append", default=[], help="場名。未指定なら学習済みの全場")
    p.add_argument("--export-probs", action="store_true", help="全組番の確率も場別に出力")
    return p.parse_args()


def test_venue(venue: str, export: bool = False) -> None:
    if not (venue_out_dir(venue) / MODEL_FILE).exists():
        print(f"  skip {venue}: モデルなし")
        return
    raw = load_years(TEST_YEARS, venue)
    if raw.empty:
        print(f"  skip {venue}: テストデータなし")
        return

    model, cfg = load_model(venue)
    # 学習期間の出走は履歴としてだけ使う
    data = RaceData(
        prepare(raw), cfg["encoders"], cfg["means"], cfg["stds"],
        history=prepare(load_years(TRAIN_YEARS, venue)), history_runs=int(cfg["history_runs"]),
        observed_features=cfg["params"]["observed_features"],
    )
    observed = cfg["params"]["observed_rate"] > 0
    metrics = evaluate(model, data, observed)
    save_summary(TEST_LABEL, venue, metrics)
    if export:
        export_probs(model, data, observed, venue_out_dir(venue) / "テスト" / "予測結果_nP3.csv")
    print(f"  {venue} {TEST_LABEL} {len(data):,}レース: {format_metrics(metrics)}")


def main():
    args = parse_args()
    venues = args.venue or [
        v for v in list_venues() if (venue_out_dir(v) / MODEL_FILE).exists()
    ]
    print("場別テスト:", " ".join(venues))
    for venue in venues:
        test_venue(venue, args.export_probs)
    print_summary()


if __name__ == "__main__":
    main()
