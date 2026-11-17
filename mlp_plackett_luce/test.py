#!/usr/bin/env python3
"""場ごとの 2025 テスト評価。場のモデルとデータは混ぜない。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import TEST_YEARS, list_venues, venue_out_dir, venue_test_dir  # noqa: E402
from dataset import load_years, prepare  # noqa: E402
from model import RaceStrengthMLP  # noqa: E402
from trainer import device, evaluate_trifecta, export_all_probs, to_jsonable  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--venue", action="append", default=[], help="場名。未指定なら学習済みの全場")
    return p.parse_args()


def eval_venue(venue: str) -> dict | None:
    out_dir = venue_out_dir(venue)
    cfg_path = out_dir / "mlp_pl_config.json"
    model_path = out_dir / "mlp_pl_model.pt"
    if not cfg_path.exists() or not model_path.exists():
        print(f"  skip {venue}: モデルなし")
        return None

    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    enc = cfg["encoders"]
    means = np.asarray(cfg["means"], dtype=np.float32)
    stds = np.asarray(cfg["stds"], dtype=np.float32)
    params = cfg["params"]

    df = prepare(load_years(TEST_YEARS, venue))
    if df.empty:
        print(f"  skip {venue}: 2025データなし")
        return None
    print(f"  {venue}: rows={len(df):,} races={df.groupby(['開催日','日目','レース']).ngroups:,}")

    model = RaceStrengthMLP(
        vocab_sizes=[max(d.values()) + 1 for d in (enc[c] for c in cfg["cat_cols"])],
        n_num=len(cfg["num_cols"]),
        emb_dim=int(params["emb_dim"]),
        hidden_dims=[int(params["hidden_dim"])] * int(params["n_layers"]),
        dropout=float(params["dropout"]),
        activation=str(params.get("activation", "relu")),
    )
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model = model.to(device())

    test_dir = venue_test_dir(venue)
    test_dir.mkdir(parents=True, exist_ok=True)
    metrics, summary = evaluate_trifecta(
        model, df, enc, means, stds, int(params["batch_size"])
    )
    summary.to_csv(test_dir / "評価結果.csv", index=False)
    row = {"場": venue, **metrics}
    pd.DataFrame([row]).to_csv(test_dir / "テストメトリクス.csv", index=False)
    export_all_probs(
        model, df, enc, means, stds,
        test_dir / "予測結果_nP3.csv",
        batch_size=int(params["batch_size"]),
    )
    print(json.dumps(to_jsonable(row), ensure_ascii=False, indent=2))
    return row


def main():
    args = parse_args()
    venues = args.venue or [
        v for v in list_venues() if (venue_out_dir(v) / "mlp_pl_model.pt").exists()
    ]
    print("場別テスト:", " ".join(venues))
    rows = []
    for venue in venues:
        row = eval_venue(venue)
        if row:
            rows.append(row)
    if rows:
        summary = pd.DataFrame(rows)
        out = venue_out_dir(venues[0]).parent / "場別テストまとめ.csv"
        summary.to_csv(out, index=False, encoding="UTF-8-sig")
        print(f"Saved → {out}")


if __name__ == "__main__":
    main()
