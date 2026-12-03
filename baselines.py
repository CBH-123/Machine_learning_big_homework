"""与 TCN 使用相同时间边界的零预测和 Ridge 回归基线。"""
from math import sqrt
from statistics import fmean

import numpy as np

import features as m

RIDGE_ALPHA = 1.0


def _validate_target(target):
    if target not in ("close_close", "open_open"):
        raise ValueError(f"未知的预测标签：{target}")


def zero_predictions(rows, forecasts, target="close_close"):
    """在相同时点上预测零收益，点位口径由预测标签决定。"""
    _validate_target(target)
    prices = {str(row["date"]): row for row in rows}
    next_session = {str(a["date"]): str(b["date"]) for a, b in zip(rows, rows[1:])}
    return [{
        "model": "zero_return",
        "asof_date": rec["asof_date"],
        "target_date": rec["target_date"],
        "prediction_target": target,
        "close_asof": prices[rec["asof_date"]]["close"],
        "predicted_return": 0.0,
        "predicted_close": None if target == "open_open" else prices[rec["asof_date"]]["close"],
        **({"label_end_date": next_session.get(rec["target_date"])} if target == "open_open" else {}),
    } for rec in forecasts]


def rolling_ridge(rows, first, last, alpha=RIDGE_ALPHA, target="close_close"):
    """滚动训练带未惩罚截距的 Ridge，标签与 TCN 保持一致。"""
    _validate_target(target)
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Ridge alpha 必须为正数")
    x = m.build_features(rows)
    close = np.array([r["close"] for r in rows])
    open_ = np.array([r["open"] for r in rows])
    if target == "open_open":
        returns = open_[2:] / open_[1:-1] - 1
        label_offset = 2
    else:
        returns = close[1:] / close[:-1] - 1
        label_offset = 1
    eligible = np.flatnonzero(np.isfinite(x).all(axis=1))
    signals = [i for i in eligible if i + 1 < len(rows) and first <= rows[i + 1]["date"] <= last]
    forecasts = []
    fit_id = 0
    for offset, i in enumerate(signals):
        asof = rows[i]["date"]
        if offset % m.REFIT_EVERY == 0:
            # 特征行 j 的答案在 j + label_offset 才揭晓。
            train = eligible[eligible + label_offset <= i][-m.TRAIN_WINDOW:]
            if len(train) != m.TRAIN_WINDOW:
                raise ValueError(f"{asof} has only {len(train)} mature rows")
            mean = x[train].mean(axis=0)
            scale = np.maximum(x[train].std(axis=0), 1e-8)
            train_x = np.clip((x[train] - mean) / scale, -6, 6)
            design = np.column_stack((np.ones(len(train)), train_x))
            train_y = returns[train] * 100
            penalty = np.eye(design.shape[1]) * alpha
            penalty[0, 0] = 0.0
            coefs = np.linalg.solve(design.T @ design + penalty, design.T @ train_y)
            fit_id += 1
            fit_asof = str(asof)
            max_training_label_date = str(rows[train[-1] + label_offset]["date"])
            if max_training_label_date > fit_asof:
                raise ValueError("Ridge 训练标签越过预测时点")
        scaled = np.clip((x[i] - mean) / scale, -6, 6)
        prediction = float(np.r_[1.0, scaled] @ coefs / 100)
        if not np.isfinite(prediction):
            raise ValueError(f"Nonfinite Ridge prediction for {asof}")
        forecasts.append({
            "model": "ridge",
            "asof_date": str(asof),
            "target_date": str(rows[i + 1]["date"]),
            "prediction_target": target,
            "close_asof": float(close[i]),
            "predicted_return": prediction,
            "predicted_close": None if target == "open_open" else float(close[i] * (1 + prediction)),
            **({"label_end_date": str(rows[i + 2]["date"]) if i + 2 < len(rows) else None}
               if target == "open_open" else {}),
            "fit_id": fit_id,
            "fit_asof": fit_asof,
            "max_training_label_date": max_training_label_date,
            "n_train": m.TRAIN_WINDOW,
        })
    if not forecasts:
        raise ValueError("No usable signal dates")
    return forecasts


def prediction_metrics(rows, forecasts, model=None, target="close_close"):
    """按标签口径评分；未揭晓的开盘收益不计分，也不换算为收盘点位。"""
    _validate_target(target)
    if not forecasts:
        raise ValueError("预测记录不能为空")
    prices = {str(row["date"]): row for row in rows}
    indices = {str(row["date"]): i for i, row in enumerate(rows)}
    return_errors, price_errors, directions = [], [], []
    for rec in forecasts:
        if rec.get("prediction_target", "close_close") != target:
            raise ValueError("预测标签与评估口径不一致")
        asof, execution = prices[rec["asof_date"]], prices[rec["target_date"]]
        if indices[rec["target_date"]] != indices[rec["asof_date"]] + 1:
            raise ValueError("预测目标必须是信号之后的下一交易日")
        if target == "open_open":
            end = indices[rec["target_date"]] + 1
            if end == len(rows):
                continue
            label_end = rows[end]
            if rec.get("label_end_date") not in (None, str(label_end["date"])):
                raise ValueError("开盘收益标签结束日必须是成交后的下一交易日")
            actual_return = label_end["open"] / execution["open"] - 1
        else:
            actual_return = execution["close"] / asof["close"] - 1
            price_errors.append(rec["predicted_close"] - execution["close"])
        return_errors.append(rec["predicted_return"] - actual_return)
        directions.append((rec["predicted_return"] > 0) == (actual_return > 0))
    return {
        "model": model or forecasts[0].get("model", "unknown"),
        "prediction_target": target,
        "n_samples": len(return_errors),
        "n_unscored": len(forecasts) - len(return_errors),
        "direction_accuracy": fmean(directions) if directions else None,
        "return_mae": fmean(abs(error) for error in return_errors) if return_errors else None,
        "return_rmse": sqrt(fmean(error * error for error in return_errors)) if return_errors else None,
        "price_mae_points": fmean(abs(error) for error in price_errors) if price_errors else None,
        "price_rmse_points": sqrt(fmean(error * error for error in price_errors)) if price_errors else None,
    }
