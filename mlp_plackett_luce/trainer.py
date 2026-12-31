from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch

from config import (
    CAT_COLS, DEVICE, EPOCHS_RANGE, HISTORY_RUNS, NUM_COLS, SUMMARY_CSV,
    TEST_LABEL, TOP_N, VALID_LABEL, venue_out_dir,
)
from dataset import OBSERVED_SIZES, RaceData, vocab_sizes
from lstm import RaceStrengthLSTM
from plackett_luce import TRIFECTAS, plackett_luce_nll, trifecta_probs

MODEL_FILE = "lstm_pl_model.pt"
CONFIG_FILE = "lstm_pl_config.json"
SUMMARY_METRICS = ["NLL", *[f"Top{k}(%)" for k in TOP_N]]


def build_model(enc: dict, params: dict) -> RaceStrengthLSTM:
    n_observed = sum(OBSERVED_SIZES[f] for f in params["observed_features"])
    return RaceStrengthLSTM(
        vocab_sizes=vocab_sizes(enc),
        n_num=len(NUM_COLS) + n_observed,
        emb_dim=int(params["emb_dim"]),
        hidden_dim=int(params["hidden_dim"]),
        n_layers=int(params["n_layers"]),
        dropout=float(params["dropout"]),
        activation=str(params.get("activation", "relu")),
    )


# ---------- 評価 ----------

@torch.no_grad()
def predict(model: RaceStrengthLSTM, data: RaceData, observed: bool, batch_size: int = 1024) -> torch.Tensor:
    """全レースの log(強さ) (R, 6)。observed: 過去走の結果を入力するか"""
    model.eval()
    device = next(model.parameters()).device
    batches = data.batches(batch_size, device, observed_rate=float(observed))
    return torch.cat([model(b.cat, b.num, b.run_len) for b in batches]).cpu()


def evaluate(model: RaceStrengthLSTM, data: RaceData, observed: bool) -> dict:
    """NLL（Plackett-Luce、完走艇の着順全体）と 3連単の Top-K 的中率"""
    z = predict(model, data, observed)
    probs = trifecta_probs(z, data.mask)  # (R, 120)
    actual = (TRIFECTAS == data.order[:, None, :3]).all(-1)  # 実際の3連単の列
    rank = (probs > probs[actual][:, None]).sum(1) + 1  # 実際の組番が確率の高い順で何番目か
    return {
        "n_races": len(data),
        "nll": plackett_luce_nll(z, data.order, data.order_len).mean().item(),
        **{f"top{k}": (rank <= k).double().mean().item() for k in TOP_N},
    }


def format_metrics(m: dict) -> str:
    return f"NLL={m['nll']:.4f}  " + "  ".join(f"Top{k}={100 * m[f'top{k}']:.2f}%" for k in TOP_N)


# ---------- 学習 ----------

def train_epoch(model, data: RaceData, optim, params: dict, device) -> float:
    model.train()
    total = torch.zeros((), device=device)
    batches = data.batches(
        int(params["batch_size"]), device, shuffle=True, observed_rate=params["observed_rate"]
    )
    for b in batches:
        loss = plackett_luce_nll(model(b.cat, b.num, b.run_len), b.order, b.order_len).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optim.step()
        total += loss.detach() * len(b.order)
    return total.item() / len(data)


def fit_model(
    train: RaceData, valid: RaceData, enc: dict, params: dict, *, verbose: bool = True, device=DEVICE
) -> tuple[RaceStrengthLSTM, list[dict]]:
    """params["epochs"] 回を最後まで学習し、最終エポックのモデルと各エポックの記録を返す。"""
    model = build_model(enc, params).to(device)
    optim = torch.optim.AdamW(
        model.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"])
    )
    epochs = int(params["epochs"])
    plateau = params["scheduler"] == "plateau"
    if plateau:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode="min", factor=0.5, patience=3)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

    history = []
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        train_nll = train_epoch(model, train, optim, params, device)
        metrics = evaluate(model, valid, params["observed_rate"] > 0)
        sched.step(metrics["nll"]) if plateau else sched.step()
        history.append({"epoch": epoch, "train_nll": train_nll, **metrics})
        if verbose:
            print(f"  epoch {epoch:02d}/{epochs}  train_nll={train_nll:.4f}  "
                  f"検証: {format_metrics(metrics)}  ({time.monotonic() - start:.0f}秒)", flush=True)
    return model, history


# ---------- Optuna ----------

def suggest_params(trial: optuna.Trial) -> dict:
    return {
        "epochs": trial.suggest_int("epochs", *EPOCHS_RANGE),
        "n_layers": trial.suggest_int("n_layers", 2, 3),
        "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "hidden_dim": trial.suggest_categorical("hidden_dim", [32, 64, 128]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.4),
        "emb_dim": trial.suggest_categorical("emb_dim", [4, 8, 16]),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "activation": trial.suggest_categorical("activation", ["relu", "gelu", "silu"]),
        "scheduler": trial.suggest_categorical("scheduler", ["cosine", "plateau"]),
    }


def optuna_search(
    train: RaceData, valid: RaceData, enc: dict, n_trials: int, fixed: dict, *, device=DEVICE
) -> tuple[dict, optuna.Study]:
    """検証 NLL が最小のハイパーパラメータを探す。
    途中打ち切りはせず、Top-K も trial ごとに記録する。fixed は探索しない設定。
    """

    def objective(trial: optuna.Trial) -> float:
        params = {**suggest_params(trial), **fixed}
        start = time.monotonic()
        _, history = fit_model(train, valid, enc, params, verbose=False, device=device)
        metrics = history[-1]
        for key, value in metrics.items():
            trial.set_user_attr(key, value)
        if device == "mps":
            torch.mps.empty_cache()
        print(f"  trial {trial.number + 1:02d}/{n_trials}  {format_metrics(metrics)}  "
              f"({params['epochs']}エポック, {time.monotonic() - start:.0f}秒)", flush=True)
        return metrics["nll"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials)
    return {**study.best_params, **fixed}, study


# ---------- 保存・読込 ----------

def save_model(venue: str, model, enc: dict, means: np.ndarray, stds: np.ndarray,
               params: dict, extra: dict) -> Path:
    out_dir = venue_out_dir(venue)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / MODEL_FILE)
    config = {
        "venue": venue,
        "sequence": "racer_runs",
        "history_runs": HISTORY_RUNS,
        "params": params,
        **extra,
        "cat_cols": CAT_COLS,
        "num_cols": NUM_COLS,
        "means": means.tolist(),
        "stds": stds.tolist(),
        "encoders": enc,
    }
    (out_dir / CONFIG_FILE).write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return out_dir


def load_model(venue: str, device=DEVICE) -> tuple[RaceStrengthLSTM, dict]:
    """学習済みモデルと、前処理に必要な設定（encoders / means / stds / history_runs）"""
    out_dir = venue_out_dir(venue)
    cfg = json.loads((out_dir / CONFIG_FILE).read_text(encoding="utf-8"))
    if cfg["cat_cols"] != CAT_COLS or cfg["num_cols"] != NUM_COLS:
        raise ValueError(f"{venue}: 学習時と特徴量が違います。再学習してください")
    cfg["means"] = np.asarray(cfg["means"], dtype=np.float32)
    cfg["stds"] = np.asarray(cfg["stds"], dtype=np.float32)
    model = build_model(cfg["encoders"], cfg["params"])
    model.load_state_dict(torch.load(out_dir / MODEL_FILE, map_location="cpu", weights_only=True))
    return model.to(device), cfg


def save_summary(label: str, venue: str, m: dict) -> pd.DataFrame:
    """
    場別の NLL と Top-K を1つの CSV にまとめる。
    同じ区分・場の行は上書きし、区分ごとに全場（レース数で加重平均）の行を付け直す。
    学習し直した場（検証の行を書く時）は、前のモデルのテスト結果も消す。
    """
    digits = {"NLL": 4, **{f"Top{k}(%)": 2 for k in TOP_N}}
    rows = pd.DataFrame([{
        "区分": label, "場": venue, "レース数": m["n_races"],
        "NLL": m["nll"],
        **{f"Top{k}(%)": 100 * m[f"top{k}"] for k in TOP_N},
    }]).round(digits)
    if SUMMARY_CSV.exists():
        old = pd.read_csv(SUMMARY_CSV)
        replaced = (old["場"] == venue) & ((old["区分"] == label) | (label == VALID_LABEL))
        rows = pd.concat([old[(old["場"] != "全場") & ~replaced], rows], ignore_index=True)

    blocks = []
    for phase in dict.fromkeys([VALID_LABEL, TEST_LABEL, *rows["区分"]]):  # 検証 → テストの順
        part = rows[rows["区分"] == phase].sort_values("場")
        if part.empty:
            continue
        n = part["レース数"]
        total = part[SUMMARY_METRICS].mul(n, axis=0).sum() / n.sum()
        blocks += [pd.DataFrame([{"区分": phase, "場": "全場", "レース数": n.sum(), **total}]), part]
    table = pd.concat(blocks, ignore_index=True).round(digits)
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")
    return table


def print_summary() -> None:
    if SUMMARY_CSV.exists():
        print(f"\n場別結果 → {SUMMARY_CSV}")
        print(pd.read_csv(SUMMARY_CSV).to_string(index=False))


def export_probs(model: RaceStrengthLSTM, data: RaceData, observed: bool, out_csv: Path) -> None:
    """各レースの全 3連単確率を、レースごとに確率の高い順で CSV 保存"""
    probs = trifecta_probs(predict(model, data, observed), data.mask).numpy().ravel()
    boats = data.boats[:, TRIFECTAS].reshape(-1, 3)  # 組番（艇番）
    race = np.repeat(np.arange(len(data)), len(TRIFECTAS))
    keep = (boats > 0).all(1).numpy()  # 空き枠を含む組を除く
    table = data.keys.iloc[race[keep]].reset_index(drop=True)
    table["組番"] = ["-".join(map(str, b)) for b in boats[keep].tolist()]
    table["確率"] = probs[keep]
    table = table.iloc[np.lexsort((-probs[keep], race[keep]))]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
