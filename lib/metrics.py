"""Почасовые ошибки и попадания в суточные пики."""

import numpy as np
import pandas as pd


def metrics(y, pred):
    y, pred = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    valid = np.isfinite(y) & np.isfinite(pred)
    y, pred = y[valid], pred[valid]
    if not len(y):
        return dict(n=0, MAE=np.nan, RMSE=np.nan, WAPE_pct=np.nan, MAPE_pct=np.nan, R2=np.nan)

    error = np.abs(y - pred)
    total = np.abs(y).sum()
    nonzero = y != 0
    variance = np.square(y - y.mean()).sum()
    return {
        "n": len(y),
        "MAE": error.mean(),
        "RMSE": np.sqrt(np.mean(error**2)),
        "WAPE_pct": error.sum() / total * 100 if total else np.nan,
        "MAPE_pct": np.mean(error[nonzero] / np.abs(y[nonzero])) * 100 if nonzero.any() else np.nan,
        "R2": 1 - np.square(error).sum() / variance if variance else np.nan,
    }


PEAK_SIZES = (1, 3, 5)


def daily_peak_results(frame):
    """Считает совпадения и ошибки отдельно для каждых полных суток."""
    rows = []
    for day, group in frame.groupby(frame.ds.dt.normalize()):
        expected = pd.date_range(day, periods=24, freq="h")
        if not group.ds.sort_values().reset_index(drop=True).equals(pd.Series(expected)):
            continue
        if not np.isfinite(group[["y", "y_pred"]]).all().all():
            continue

        actual = group.sort_values(["y", "ds"], ascending=[False, True])
        predicted = group.sort_values(["y_pred", "ds"], ascending=[False, True])
        peaks = actual.head(3)
        peak_error = (peaks.y - peaks.y_pred).abs()
        nonzero = peaks.y.ne(0)
        rows.append({
            "date": day,
            "actual_top3": " | ".join(peaks.ds.dt.strftime("%H:%M")),
            "predicted_top3": " | ".join(predicted.ds.head(3).dt.strftime("%H:%M")),
            "peak_MAE": peak_error.mean(),
            "peak_relative_error_sum": (peak_error[nonzero] / peaks.y[nonzero].abs()).sum(),
            "peak_nonzero_hours": nonzero.sum(),
            **{
                f"top{size}_hits": len(set(actual.ds.head(size)) & set(predicted.ds.head(size)))
                for size in PEAK_SIZES
            },
        })
    columns = ["date", "actual_top3", "predicted_top3", "peak_MAE", "peak_relative_error_sum",
               "peak_nonzero_hours", *(f"top{size}_hits" for size in PEAK_SIZES)]
    return pd.DataFrame(rows, columns=columns)


def peak_metrics(daily):
    days = len(daily)
    hits = {size: int(daily[f"top{size}_hits"].sum()) for size in PEAK_SIZES}
    nonzero = daily.peak_nonzero_hours.sum()
    return {
        "complete_days": days,
        **{f"top{size}_hits": hits[size] for size in PEAK_SIZES},
        **{f"top{size}_pct": 100 * hits[size] / (size * days) if days else np.nan for size in PEAK_SIZES},
        "peak_MAPE_pct": 100 * daily.peak_relative_error_sum.sum() / nonzero if nonzero else np.nan,
        "peak_MAE": daily.peak_MAE.mean(),
        "full_peak_days": int(daily.top3_hits.eq(3).sum()),
        "missed_peak_days": int(daily.top3_hits.eq(0).sum()),
    }
