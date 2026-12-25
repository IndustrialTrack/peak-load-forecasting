"""Единые метрики для всех методов (Задача 1).

Считаются:

* MAE, MSE, RMSE, MAPE, R², MASE;
* пиковый режим: Top-1 / Top-3 / Top-5 hit rate;
* MAPE в фактические пиковые часы (по умолчанию Top-3 каждого полного дня).

Top-N считается только по полным суткам (24 часа с известным фактом),
чтобы сравнивать методы на одном и том же наборе дней.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)

METRIC_COLUMNS = {
    "n_obs": "Оценено часов",
    "n_days": "Полных суток",
    "mae": "MAE, МВт·ч",
    "mse": "MSE",
    "rmse": "RMSE, МВт·ч",
    "mase": "MASE",
    "mape": "MAPE, %",
    "r2": "R²",
    "top1": "Top-1, %",
    "top3": "Top-3, %",
    "top5": "Top-5, %",
    "peak_mape": "MAPE пиковых часов (Top-3), %",
}


def mean_absolute_scaled_error(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    y_train: np.ndarray | pd.Series,
    m: int = 24,
) -> float:
    """MASE относительно сезонно-наивного прогноза на обучающем ряду."""
    train = np.asarray(y_train, dtype=float)
    train = train[~np.isnan(train)]
    if len(train) <= m:
        return float("nan")
    naive_errors = np.abs(train[m:] - train[:-m])
    naive_errors = naive_errors[~np.isnan(naive_errors)]
    mae_naive = float(np.mean(naive_errors)) if len(naive_errors) else float("nan")
    if not np.isfinite(mae_naive) or mae_naive == 0:
        return float("nan")
    return float(mean_absolute_error(y_true, y_pred) / mae_naive)


def full_day_dates(
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    actual_col: str = "actual_mw",
) -> pd.Index:
    """Даты, в которых ровно 24 строки и все 24 факта известны."""
    grouped = df.groupby(date_col, sort=False).agg(
        rows=(actual_col, "size"),
        actual=(actual_col, "count"),
    )
    return grouped.index[(grouped["rows"] == 24) & (grouped["actual"] == 24)]


def top_n_hit_rate(
    df: pd.DataFrame,
    n: int,
    *,
    date_col: str = "date",
    actual_col: str = "actual_mw",
    pred_col: str = "forecast_mw",
) -> tuple[float, int, int]:
    """Top-N hit rate по полным суткам.

    Возвращает ``(hit_rate_percent, hits, total)``, где ``total = n * дни``.
    """
    dates = full_day_dates(df, date_col=date_col, actual_col=actual_col)
    subset = df[df[date_col].isin(dates)]
    hits = 0
    total = 0
    for _, day in subset.groupby(date_col, sort=False):
        actual = day[actual_col].to_numpy(dtype=float)
        pred = day[pred_col].to_numpy(dtype=float)
        actual_top = set(np.argsort(actual, kind="stable")[-n:])
        pred_top = set(np.argsort(pred, kind="stable")[-n:])
        hits += len(actual_top & pred_top)
        total += n
    rate = (hits / total * 100.0) if total else float("nan")
    return float(rate), int(hits), int(total)


def peak_hour_mape(
    df: pd.DataFrame,
    n: int = 3,
    *,
    date_col: str = "date",
    actual_col: str = "actual_mw",
    pred_col: str = "forecast_mw",
) -> float:
    """MAPE по фактическим Top-N часам каждого полного дня."""
    dates = full_day_dates(df, date_col=date_col, actual_col=actual_col)
    subset = df[df[date_col].isin(dates)]
    errors: list[np.ndarray] = []
    for _, day in subset.groupby(date_col, sort=False):
        actual = day[actual_col].to_numpy(dtype=float)
        pred = day[pred_col].to_numpy(dtype=float)
        idx = np.argsort(actual, kind="stable")[-n:]
        mask = actual[idx] != 0
        if mask.any():
            errors.append(np.abs((actual[idx][mask] - pred[idx][mask]) / actual[idx][mask]))
    if not errors:
        return float("nan")
    return float(np.concatenate(errors).mean() * 100.0)


def evaluate_forecast(
    df: pd.DataFrame,
    *,
    actual_col: str = "actual_mw",
    pred_col: str = "forecast_mw",
    date_col: str = "date",
    train_series: pd.Series | None = None,
    m: int = 24,
) -> dict[str, Any]:
    """Считает полный набор обязательных метрик по одному прогнозу."""
    mask = df[actual_col].notna() & df[pred_col].notna()
    y_true = df.loc[mask, actual_col].to_numpy(dtype=float)
    y_pred = df.loc[mask, pred_col].to_numpy(dtype=float)
    n_obs = len(y_true)

    if n_obs == 0:
        return {
            "n_obs": 0,
            "n_days": 0,
            "mae": float("nan"),
            "mse": float("nan"),
            "rmse": float("nan"),
            "mase": float("nan"),
            "mape": float("nan"),
            "r2": float("nan"),
            "top1": float("nan"),
            "top3": float("nan"),
            "top5": float("nan"),
            "peak_mape": float("nan"),
        }

    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100.0)
    r2 = float(r2_score(y_true, y_pred)) if n_obs > 1 else float("nan")
    mase = (
        mean_absolute_scaled_error(y_true, y_pred, train_series, m=m)
        if train_series is not None
        else float("nan")
    )

    top1, _, _ = top_n_hit_rate(
        df, 1, date_col=date_col, actual_col=actual_col, pred_col=pred_col
    )
    top3, _, _ = top_n_hit_rate(
        df, 3, date_col=date_col, actual_col=actual_col, pred_col=pred_col
    )
    top5, _, _ = top_n_hit_rate(
        df, 5, date_col=date_col, actual_col=actual_col, pred_col=pred_col
    )
    peak_mape = peak_hour_mape(
        df, 3, date_col=date_col, actual_col=actual_col, pred_col=pred_col
    )

    return {
        "n_obs": int(n_obs),
        "n_days": int(len(full_day_dates(df, date_col=date_col, actual_col=actual_col))),
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "mase": mase,
        "mape": mape,
        "r2": r2,
        "top1": float(top1),
        "top3": float(top3),
        "top5": float(top5),
        "peak_mape": float(peak_mape),
    }


def evaluate_by_month(
    df: pd.DataFrame,
    *,
    actual_col: str = "actual_mw",
    pred_col: str = "forecast_mw",
    date_col: str = "date",
    train_series: pd.Series | None = None,
    m: int = 24,
) -> pd.DataFrame:
    """Метрики по календарным месяцам (для отчёта по периодам)."""
    work = df.copy()
    work["_month"] = pd.to_datetime(work[date_col]).dt.to_period("M").astype(str)
    rows: list[dict[str, Any]] = []
    for month, chunk in work.groupby("_month", sort=True):
        row: dict[str, Any] = {"month": month}
        row.update(
            evaluate_forecast(
                chunk,
                actual_col=actual_col,
                pred_col=pred_col,
                date_col=date_col,
                train_series=train_series,
                m=m,
            )
        )
        rows.append(row)
    return pd.DataFrame(rows)


def metrics_to_row(metrics: dict[str, Any]) -> dict[str, Any]:
    """Переводит английские ключи метрик в русские заголовки CSV."""
    return {METRIC_COLUMNS[key]: value for key, value in metrics.items() if key in METRIC_COLUMNS}
