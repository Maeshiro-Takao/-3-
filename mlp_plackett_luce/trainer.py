"""学習ループ・Optuna・Early Stopping・評価"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import torch
from torch.utils.data import DataLoader

from config import AUX_BOAT1_WEIGHT, CAT_COLS, NUM_COLS, TOP_N
from dataset import RaceDataset, actual_trifecta, collate_races, vocab_sizes
from model import RaceStrengthMLP
from plackett_luce import (
    boat1_first_bce,
    brier_and_calibration,
    plackett_luce_nll,
    topk_hit,
    trifecta_probs_from_log_strength,
)


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def make_loader(ds: RaceDataset, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_races,
        num_workers=0,
    )


def build_model(enc: dict, params: dict) -> RaceStrengthMLP:
    n_layers = int(params["n_layers"])
    hidden = int(params["hidden_dim"])
    hidden_dims = [hidden] * n_layers
    return RaceStrengthMLP(
        vocab_sizes=vocab_sizes(enc),
        n_num=len(NUM_COLS),
        emb_dim=int(params["emb_dim"]),
        hidden_dims=hidden_dims,
        dropout=float(params["dropout"]),
        activation=str(params.get("activation", "relu")),
    )


@torch.no_grad()
def evaluate_nll(model: RaceStrengthMLP, loader: DataLoader, dev: torch.device) -> float:
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        cat = batch["cat"].to(dev)
        num = batch["num"].to(dev)
        mask = batch["mask"].to(dev)
        order = batch["order"].to(dev)
        order_len = batch["order_len"].to(dev)
        log_s = model(cat, num, mask)
        loss = plackett_luce_nll(log_s, mask, order, order_len)
        bs = cat.size(0)
        total += float(loss.item()) * bs
        n += bs
    return total / max(n, 1)


def train_one_epoch(
    model: RaceStrengthMLP,
    loader: DataLoader,
    optim: torch.optim.Optimizer,
    dev: torch.device,
    *,
    aux_weight: float = AUX_BOAT1_WEIGHT,
) -> tuple[float, float]:
    model.train()
    total_pl, total_aux, n = 0.0, 0.0, 0
    for batch in loader:
        cat = batch["cat"].to(dev)
        num = batch["num"].to(dev)
        mask = batch["mask"].to(dev)
        boats = batch["boats"].to(dev)
        order = batch["order"].to(dev)
        order_len = batch["order_len"].to(dev)
        optim.zero_grad(set_to_none=True)
        log_s = model(cat, num, mask)
        pl = plackett_luce_nll(log_s, mask, order, order_len)
        aux = boat1_first_bce(log_s, boats, mask, order, order_len)
        loss = pl + float(aux_weight) * aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optim.step()
        bs = cat.size(0)
        total_pl += float(pl.item()) * bs
        total_aux += float(aux.item()) * bs
        n += bs
    return total_pl / max(n, 1), total_aux / max(n, 1)


def fit_model(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame | None,
    enc: dict,
    means: np.ndarray,
    stds: np.ndarray,
    params: dict,
    *,
    max_epochs: int = 50,
    patience: int = 8,
    scheduler_type: str = "cosine",
    verbose: bool = True,
    train_ds: RaceDataset | None = None,
    valid_ds: RaceDataset | None = None,
    trial: optuna.Trial | None = None,
) -> tuple[RaceStrengthMLP, dict]:
    """Early Stopping 付き学習。valid がなければ train NLL で監視。"""
    dev = device()
    if train_ds is None:
        train_ds = RaceDataset(train_df, enc, means, stds, train=True)
    train_loader = make_loader(train_ds, int(params["batch_size"]), shuffle=True)
    valid_loader = None
    if valid_ds is None and valid_df is not None and len(valid_df):
        valid_ds = RaceDataset(valid_df, enc, means, stds, train=True)
    if valid_ds is not None:
        valid_loader = make_loader(valid_ds, int(params["batch_size"]), shuffle=False)

    model = build_model(enc, params).to(dev)
    optim = torch.optim.AdamW(
        model.parameters(),
        lr=float(params["lr"]),
        weight_decay=float(params["weight_decay"]),
    )
    if scheduler_type == "plateau":
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optim, mode="min", factor=0.5, patience=3
        )
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=max_epochs)

    best_state = None
    best_val = float("inf")
    bad = 0
    history = []
    use_early_stop = valid_loader is not None

    aux_weight = float(params.get("aux_boat1_weight", AUX_BOAT1_WEIGHT))
    for epoch in range(1, max_epochs + 1):
        tr, tr_aux = train_one_epoch(
            model, train_loader, optim, dev, aux_weight=aux_weight
        )
        if valid_loader is not None:
            va = evaluate_nll(model, valid_loader, dev)
            monitor = va
        else:
            va = tr
            monitor = tr

        if scheduler_type == "plateau":
            sched.step(monitor)
        else:
            sched.step()

        history.append({
            "epoch": epoch, "train_nll": tr, "train_aux_bce": tr_aux, "valid_nll": va,
        })
        if verbose:
            print(
                f"  epoch {epoch:03d}  train_nll={tr:.4f}  "
                f"aux_bce={tr_aux:.4f}  valid_nll={va:.4f}"
            )

        if trial is not None:
            trial.report(monitor, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if monitor < best_val - 1e-5:
            best_val = monitor
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        elif use_early_stop:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"  early stop at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"best_valid_nll": best_val, "history": history}


@torch.no_grad()
def evaluate_trifecta(
    model: RaceStrengthMLP,
    df: pd.DataFrame,
    enc: dict,
    means: np.ndarray,
    stds: np.ndarray,
    batch_size: int = 64,
) -> tuple[dict, pd.DataFrame]:
    """推論用データ（全出走）で 3連単指標を計算"""
    from dataset import add_features

    # df は prepare 済みを想定
    feat = add_features(df)
    ds = RaceDataset(df, enc, means, stds, train=False)
    loader = make_loader(ds, batch_size, shuffle=False)
    dev = device()
    model = model.to(dev)
    model.eval()

    # key → actual
    actuals = {}
    for key, race in feat.groupby(["開催日", "日目", "レース"], sort=False):
        a = actual_trifecta(race)
        if a is not None:
            actuals[key] = a

    rows = []
    p_actuals = []
    top1_hits = []
    top1_confs = []
    metrics_acc = {f"top{k}": 0 for k in TOP_N}
    n_races = 0

    # NLL は完走順で別途
    train_ds = RaceDataset(df, enc, means, stds, train=True)
    nll = evaluate_nll(model, make_loader(train_ds, batch_size, False), dev)

    for batch in loader:
        cat = batch["cat"].to(dev)
        num = batch["num"].to(dev)
        mask = batch["mask"].to(dev)
        boats = batch["boats"].to(dev)
        log_s = model(cat, num, mask)
        probs_list = trifecta_probs_from_log_strength(log_s, boats, mask)

        for key, probs in zip(batch["keys"], probs_list):
            actual = actuals.get(key)
            if actual is None or not probs:
                continue
            n_races += 1
            p_act = float(probs.get(actual, 0.0))
            p_actuals.append(p_act)
            ranked = sorted(probs.items(), key=lambda x: -x[1])
            top1 = ranked[0]
            top1_hits.append(int(top1[0] == actual))
            top1_confs.append(float(top1[1]))
            for k in TOP_N:
                metrics_acc[f"top{k}"] += topk_hit(probs, actual, k)

            # 上位120（または全通り）を行展開用に保持（要約は top のみ）
            rows.append({
                "開催日": key[0], "日目": key[1], "レース": key[2],
                "実際": f"{actual[0]}-{actual[1]}-{actual[2]}",
                "予測Top1": f"{top1[0][0]}-{top1[0][1]}-{top1[0][2]}",
                "予測Top1確率": top1[1],
                "実際確率": p_act,
                "n通り": len(probs),
            })

    brier, ece_truth = brier_and_calibration(p_actuals)
    # Top1 calibration ECE
    ece_top1 = _ece_binary(top1_confs, top1_hits)

    metrics = {
        "n_races": n_races,
        "nll": nll,
        **{f"top{k}_acc": metrics_acc[f"top{k}"] / max(n_races, 1) for k in TOP_N},
        "brier": brier,
        "ece_true_outcome": ece_truth,
        "ece_top1": ece_top1,
        "mean_p_actual": float(np.mean(p_actuals)) if p_actuals else float("nan"),
    }
    return metrics, pd.DataFrame(rows)


def _ece_binary(confs: list[float], hits: list[int], n_bins: int = 10) -> float:
    if not confs:
        return float("nan")
    p = np.asarray(confs, dtype=np.float64)
    y = np.asarray(hits, dtype=np.float64)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(p)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if m.any():
            ece += (m.sum() / n) * abs(y[m].mean() - p[m].mean())
    return float(ece)


@torch.no_grad()
def export_all_probs(
    model: RaceStrengthMLP,
    df: pd.DataFrame,
    enc: dict,
    means: np.ndarray,
    stds: np.ndarray,
    out_csv: Path,
    batch_size: int = 32,
) -> None:
    """各レースの全 nP3 確率を CSV 保存"""
    ds = RaceDataset(df, enc, means, stds, train=False)
    loader = make_loader(ds, batch_size, shuffle=False)
    dev = device()
    model = model.to(dev)
    model.eval()
    rows = []
    for batch in loader:
        cat = batch["cat"].to(dev)
        num = batch["num"].to(dev)
        mask = batch["mask"].to(dev)
        boats = batch["boats"].to(dev)
        log_s = model(cat, num, mask)
        for key, probs in zip(
            batch["keys"],
            trifecta_probs_from_log_strength(log_s, boats, mask),
        ):
            for (a, b, c), p in sorted(probs.items(), key=lambda x: -x[1]):
                rows.append({
                    "開催日": key[0], "日目": key[1], "レース": key[2],
                    "組番": f"{a}-{b}-{c}", "確率": p,
                })
    pd.DataFrame(rows).to_csv(out_csv, index=False)


def suggest_params(trial: optuna.Trial) -> dict:
    n_layers = trial.suggest_int("n_layers", 2, 3)
    return {
        "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "n_layers": n_layers,
        "hidden_dim": trial.suggest_categorical("hidden_dim", [32, 64, 128]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.4),
        "emb_dim": trial.suggest_categorical("emb_dim", [4, 8, 16]),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "activation": trial.suggest_categorical("activation", ["relu", "gelu", "silu"]),
        "scheduler": trial.suggest_categorical("scheduler", ["cosine", "plateau"]),
    }


def optuna_search(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    enc: dict,
    means: np.ndarray,
    stds: np.ndarray,
    n_trials: int,
    *,
    max_epochs: int = 12,
    patience: int = 4,
) -> tuple[dict, optuna.Study]:
    train_ds = RaceDataset(train_df, enc, means, stds, train=True)
    valid_ds = RaceDataset(valid_df, enc, means, stds, train=True)

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial)
        model, info = fit_model(
            train_df, valid_df, enc, means, stds, params,
            max_epochs=max_epochs, patience=patience,
            scheduler_type=params["scheduler"],
            verbose=False,
            train_ds=train_ds,
            valid_ds=valid_ds,
            trial=trial,
        )
        del model
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        return float(info["best_valid_nll"])

    study = optuna.create_study(
        direction="minimize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=3),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    best = {
        "lr": study.best_params["lr"],
        "batch_size": study.best_params["batch_size"],
        "n_layers": study.best_params["n_layers"],
        "hidden_dim": study.best_params["hidden_dim"],
        "dropout": study.best_params["dropout"],
        "emb_dim": study.best_params["emb_dim"],
        "weight_decay": study.best_params["weight_decay"],
        "activation": study.best_params["activation"],
        "scheduler": study.best_params["scheduler"],
        "aux_boat1_weight": AUX_BOAT1_WEIGHT,
    }
    return best, study


def save_artifacts(
    out_dir: Path,
    model: RaceStrengthMLP,
    enc: dict,
    means: np.ndarray,
    stds: np.ndarray,
    params: dict,
    extra: dict | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "mlp_pl_model.pt")
    payload = {
        "encoders": enc,
        "cat_cols": CAT_COLS,
        "num_cols": NUM_COLS,
        "means": means.tolist(),
        "stds": stds.tolist(),
        "params": params,
        **(extra or {}),
    }
    with open(out_dir / "mlp_pl_config.json", "w", encoding="utf-8") as f:
        json.dump(to_jsonable(payload), f, ensure_ascii=False, indent=2)
