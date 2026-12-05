"""面向下一开盘至再下一开盘收益的因果滚动预测器。"""
from __future__ import annotations

import math
from statistics import fmean
from time import perf_counter

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from torch.nn import functional as F

import features
import tcn
import utility

SEEDS = (2024, 2025, 2026)
MODELS = ("ridge_10", "ridge_100", "ridge_compact", "hgb",
          *(f"tcn_{seed}" for seed in SEEDS), "tcn_ensemble")
SELECTABLE_MODELS = ("ridge_10", "ridge_100", "ridge_compact", "hgb", "tcn_ensemble")
CONFIG = {
    "target": "open[t+2]/open[t+1]-1, features available at close[t]",
    "train_window": features.TRAIN_WINDOW, "refit_every": features.REFIT_EVERY,
    "ridge_alpha": {"ridge_10": 10.0, "ridge_100": 100.0, "ridge_compact": 100.0},
    "compact_features": utility.FEATURES,
    "hgb": {"max_iter": 80, "learning_rate": 0.03, "max_leaf_nodes": 7,
            "min_samples_leaf": 60, "l2_regularization": 10.0, "early_stopping": False,
            "random_state": 2026},
    "tcn": {"seeds": SEEDS, "epochs": tcn.EPOCHS, "lookback": tcn.LOOKBACK,
            "aggregation": "arithmetic mean of all three seeds; never select a best seed"},
}


def fit_tcn(windows, returns, seed, epochs):
    mean = windows.mean(axis=(0, 2), keepdims=True)
    scale = np.maximum(windows.std(axis=(0, 2), keepdims=True), 1e-6)
    x = torch.from_numpy(np.clip((windows - mean) / scale, -6, 6).astype(np.float32))
    y = torch.from_numpy((returns * 100).astype(np.float32))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        model = tcn.TinyTCN()
        optimizer = torch.optim.AdamW(model.parameters(), lr=tcn.LR, weight_decay=tcn.WEIGHT_DECAY)
        model.train()
        for _ in range(epochs):
            for ids in torch.randperm(len(x), generator=generator).split(tcn.BATCH):
                optimizer.zero_grad(set_to_none=True)
                loss = F.huber_loss(model(x[ids]), y[ids], delta=1.0)
                loss.backward()
                optimizer.step()
    return model.eval(), mean, scale


def rolling_predictions(rows, first, last, models=MODELS, epochs=tcn.EPOCHS):
    if not models or set(models) - set(MODELS):
        raise ValueError("未知或空的预测模型配置")
    requested = set(models)
    if "tcn_ensemble" in requested:
        requested.update(f"tcn_{seed}" for seed in SEEDS)
    x = features.build_features(rows)
    windows = np.lib.stride_tricks.sliding_window_view(x, tcn.LOOKBACK, axis=0)
    shift = tcn.LOOKBACK - 1
    opens = np.array([r["open"] for r in rows])
    labels = opens[2:] / opens[1:-1] - 1
    targets = [i for i, r in enumerate(rows) if first <= r["date"] <= last]
    if not targets:
        raise ValueError("没有目标交易日")
    fitted = {}
    output = []
    for offset, target in enumerate(targets):
        i = target - 1
        if offset % features.REFIT_EVERY == 0:
            # j 的持有区间结束于 j+2；截至 i 收盘，只能训练 j<=i-2。
            end = i - 1
            train = np.arange(end - features.TRAIN_WINDOW, end)
            if (train[0] < 60 + shift or not np.isfinite(x[train]).all() or
                    not np.isfinite(windows[train - shift]).all()):
                raise ValueError("成熟的训练样本或历史序列不足")
            started = perf_counter()
            for name in sorted(requested - {"tcn_ensemble"}):
                if offset == 0:
                    print(f"initial model: {name}", flush=True)
                if name.startswith("tcn_"):
                    fitted[name] = fit_tcn(windows[train - shift], labels[train], int(name[4:]), epochs)
                else:
                    columns = ([features.FEATURE_NAMES.index(k) for k in utility.FEATURES]
                               if name == "ridge_compact" else list(range(x.shape[1])))
                    values = x[train][:, columns]
                    mean, scale = values.mean(axis=0), np.maximum(values.std(axis=0), 1e-8)
                    design = np.clip((values - mean) / scale, -6, 6)
                    model = (HistGradientBoostingRegressor(**CONFIG["hgb"]) if name == "hgb"
                             else Ridge(alpha=CONFIG["ridge_alpha"][name]))
                    model.fit(design, labels[train] * 100)
                    fitted[name] = model, mean, scale, columns
            fit_asof = str(rows[i]["date"])
            label_date = str(rows[train[-1] + 2]["date"])
            if label_date > fit_asof:
                raise ValueError("模型训练使用了未揭晓标签")
            if offset % (10 * features.REFIT_EVERY) == 0:
                print(f"open-return fit {offset // features.REFIT_EVERY + 1:3d} asof={fit_asof} "
                      f"seconds={perf_counter()-started:.2f}", flush=True)
        rec = {"asof_date": str(rows[i]["date"]), "target_date": str(rows[target]["date"]),
               "fit_asof": fit_asof, "max_training_label_date": label_date,
               "label_end_date": str(rows[target + 1]["date"]) if target + 1 < len(rows) else None}
        predictions = {}
        for name, fitted_model in fitted.items():
            if name.startswith("tcn_"):
                model, mean, scale = fitted_model
                prediction = tcn.predict(model, windows[i-shift:i-shift+1], mean, scale, torch.device("cpu"))
            else:
                model, mean, scale, columns = fitted_model
                values = np.clip((x[i, columns] - mean) / scale, -6, 6)
                prediction = float(model.predict(values[None, :])[0] / 100)
            if not math.isfinite(prediction):
                raise ValueError(f"{name} 产生无效预测")
            predictions[name] = prediction
        if "tcn_ensemble" in requested:
            predictions["tcn_ensemble"] = fmean(predictions[f"tcn_{seed}"] for seed in SEEDS)
        output.append({**rec, **{name: predictions[name] for name in models}})
    return output


def prediction_metrics(rows, forecasts, first, last):
    rows = [r for r in rows if r["date"] <= last]
    indices = {str(r["date"]): i for i, r in enumerate(rows)}
    records = [r for r in forecasts if str(first) <= r["target_date"] <= str(last)]
    if not records:
        raise ValueError("没有可评估的预测")
    errors = {name: [] for name in ("zero_return", *MODELS)}
    directions = {name: [] for name in errors}
    for rec in records:
        target = indices[rec["target_date"]]
        if target != indices[rec["asof_date"]] + 1:
            raise ValueError("预测日期未对齐到下一交易日")
        if target + 1 == len(rows):
            continue
        actual = rows[target + 1]["open"] / rows[target]["open"] - 1
        for name in errors:
            predicted = 0.0 if name == "zero_return" else rec[name]
            errors[name].append(predicted - actual)
            directions[name].append((predicted > 0) == (actual > 0))
    output = []
    for name, values in errors.items():
        if not values:
            raise ValueError("没有已揭晓的开盘收益标签")
        output.append({"model": name, "n_samples": len(values), "n_unscored": len(records)-len(values),
                       "return_mae": fmean(abs(v) for v in values),
                       "return_rmse": math.sqrt(fmean(v*v for v in values)),
                       "direction_accuracy": fmean(directions[name])})
    zero_rmse = output[0]["return_rmse"]
    for rec in output:
        rec["rmse_improvement_vs_zero"] = 1-rec["return_rmse"]/zero_rmse if zero_rmse else 0.0
    return output
