"""Единые метрики проекта.

Определения:
* MAE / RMSE / MAPE / R² / WAPE считаются по всем часовым наблюдениям
  оцениваемого периода (pooled).
* Top-1 / Top-3 / Top-5 hit rate считаются по каждому дню как доля
  фактических пиковых часов, попавших в прогнозный Top-N, и затем
  усредняются по дням (в процентах).
* MAPE пиковых часов — MAPE только на фактических Top-3 часах дня,
  усреднённый по дням.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

ACTUAL_COLUMN = "actual_consumption"
PREDICTED_COLUMN = "predicted_consumption"
DATE_COLUMN = "date"
HOUR_COLUMN = "hour"

SUMMARY_COLUMNS = [
    "period_start",
    "period_end",
    "region",
    "approach",
    "n_days",
    "n_hours",
    "MAE",
    "RMSE",
    "MAPE",
    "R2",
    "Top1_hit",
    "Top3_hit",
    "Top5_hit",
    "Peak_MAPE",
    "Peak_MAE",
    "WAPE",
]


def _finite_pair(actual, predicted) -> tuple[np.ndarray, np.ndarray]:
    actual = np.asarray(actual, dtype=np.float64).ravel()
    predicted = np.asarray(predicted, dtype=np.float64).ravel()

    length = min(len(actual), len(predicted))
    actual = actual[:length]
    predicted = predicted[:length]

    mask = np.isfinite(actual) & np.isfinite(predicted)
    return actual[mask], predicted[mask]


def mae(actual, predicted) -> float:
    actual, predicted = _finite_pair(actual, predicted)
    if len(actual) == 0:
        return float("nan")
    return float(np.mean(np.abs(actual - predicted)))


def mse(actual, predicted) -> float:
    actual, predicted = _finite_pair(actual, predicted)
    if len(actual) == 0:
        return float("nan")
    return float(np.mean((actual - predicted) ** 2))


def rmse(actual, predicted) -> float:
    return float(np.sqrt(mse(actual, predicted)))


def mape(actual, predicted) -> float:
    actual, predicted = _finite_pair(actual, predicted)
    if len(actual) == 0:
        return float("nan")
    nonzero = actual != 0
    if not nonzero.any():
        return float("nan")
    return float(
        np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero]))
        * 100
    )


def wape(actual, predicted) -> float:
    actual, predicted = _finite_pair(actual, predicted)
    if len(actual) == 0:
        return float("nan")
    denominator = np.sum(np.abs(actual))
    if denominator == 0:
        return float("nan")
    return float(np.sum(np.abs(actual - predicted)) / denominator * 100)


def r2(actual, predicted) -> float:
    actual, predicted = _finite_pair(actual, predicted)
    if len(actual) < 2:
        return float("nan")
    denominator = np.sum((actual - actual.mean()) ** 2)
    if denominator == 0:
        return float("nan")
    return float(1 - np.sum((actual - predicted) ** 2) / denominator)


def top_n_overlap(actual, predicted, n: int) -> int:
    """Количество совпавших часов в фактическом и прогнозном Top-N."""
    actual, predicted = _finite_pair(actual, predicted)
    n = min(n, len(actual))
    if n <= 0:
        return 0
    actual_top = set(np.argsort(actual)[-n:])
    predicted_top = set(np.argsort(predicted)[-n:])
    return len(actual_top & predicted_top)


def top_n_hit_rate(actual, predicted, n: int) -> float:
    """Доля фактического Top-N, найденная моделью, в процентах (0..100)."""
    actual, predicted = _finite_pair(actual, predicted)
    n = min(n, len(actual))
    if n <= 0:
        return float("nan")
    return top_n_overlap(actual, predicted, n) / n * 100


def peak_mape(actual, predicted, n: int = 3) -> float:
    """MAPE только на фактических Top-N часах дня, в процентах."""
    actual, predicted = _finite_pair(actual, predicted)
    n = min(n, len(actual))
    if n <= 0:
        return float("nan")
    indices = np.argsort(actual)[-n:]
    selected_actual = actual[indices]
    selected_predicted = predicted[indices]
    nonzero = selected_actual != 0
    if not nonzero.any():
        return float("nan")
    return float(
        np.mean(
            np.abs(
                (selected_actual[nonzero] - selected_predicted[nonzero])
                / selected_actual[nonzero]
            )
        )
        * 100
    )


def peak_mae(actual, predicted, n: int = 3) -> float:
    """MAE только на фактических Top-N часах дня."""
    actual, predicted = _finite_pair(actual, predicted)
    n = min(n, len(actual))
    if n <= 0:
        return float("nan")
    indices = np.argsort(actual)[-n:]
    return float(np.mean(np.abs(actual[indices] - predicted[indices])))


def evaluate_day(
    actual,
    predicted,
    *,
    peak_sizes: Sequence[int] = (1, 3, 5),
    peak_for_mape: int = 3,
) -> dict[str, float]:
    """Метрики одного дня (24 часа)."""
    actual, predicted = _finite_pair(actual, predicted)

    result: dict[str, float] = {
        "n_hours": int(len(actual)),
        "MAE": mae(actual, predicted),
        "MSE": mse(actual, predicted),
        "RMSE": rmse(actual, predicted),
        "MAPE": mape(actual, predicted),
        "R2": r2(actual, predicted),
        "WAPE": wape(actual, predicted),
        "Peak_MAPE": peak_mape(actual, predicted, peak_for_mape),
        "Peak_MAE": peak_mae(actual, predicted, peak_for_mape),
    }

    for n in peak_sizes:
        result[f"Top{n}_hit"] = top_n_hit_rate(actual, predicted, n)

    return result


def evaluate_frame(
    frame: pd.DataFrame,
    *,
    date_column: str = DATE_COLUMN,
    hour_column: str | None = HOUR_COLUMN,
    actual_column: str = ACTUAL_COLUMN,
    predicted_column: str = PREDICTED_COLUMN,
    peak_sizes: Sequence[int] = (1, 3, 5),
    peak_for_mape: int = 3,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Считает дневные и сводные метрики для таблицы прогнозов.

    Returns
    -------
    per_day:
        Таблица с метриками по каждому дню (колонки ``date`` и метрики).
    summary:
        Словарь сводных метрик по всему периоду.
    """
    if date_column not in frame.columns:
        raise ValueError(f"Нет столбца {date_column!r}")
    if actual_column not in frame.columns or predicted_column not in frame.columns:
        raise ValueError("Нет столбцов actual_consumption/predicted_consumption")

    data = frame.copy()
    data[date_column] = pd.to_datetime(data[date_column], errors="coerce")
    data = data.dropna(subset=[date_column])
    if hour_column and hour_column in data.columns:
        data = data.sort_values([date_column, hour_column])

    rows: list[dict[str, float | pd.Timestamp]] = []
    for day, group in data.groupby(date_column, sort=True):
        metrics = evaluate_day(
            group[actual_column].to_numpy(),
            group[predicted_column].to_numpy(),
            peak_sizes=peak_sizes,
            peak_for_mape=peak_for_mape,
        )
        metrics["date"] = pd.Timestamp(day)
        rows.append(metrics)

    per_day = pd.DataFrame(rows)
    if per_day.empty:
        per_day = pd.DataFrame(columns=["date", "n_hours"])

    summary = summarize(per_day, data, date_column=date_column)
    return per_day, summary


def summarize(
    per_day: pd.DataFrame,
    frame: pd.DataFrame,
    *,
    date_column: str = DATE_COLUMN,
    actual_column: str = ACTUAL_COLUMN,
    predicted_column: str = PREDICTED_COLUMN,
) -> dict[str, float]:
    """Сводные метрики: MAE/RMSE/MAPE/R² pooled, Top-N и Peak — по дням."""
    actual = frame[actual_column].to_numpy()
    predicted = frame[predicted_column].to_numpy()

    dates = pd.to_datetime(frame[date_column], errors="coerce").dropna()
    summary: dict[str, float] = {
        "n_days": int(len(per_day)),
        "n_hours": int(len(frame)),
        "period_start": dates.min().strftime("%Y-%m-%d") if len(dates) else "",
        "period_end": dates.max().strftime("%Y-%m-%d") if len(dates) else "",
        "MAE": mae(actual, predicted),
        "RMSE": rmse(actual, predicted),
        "MAPE": mape(actual, predicted),
        "R2": r2(actual, predicted),
        "WAPE": wape(actual, predicted),
    }

    for column in ("Top1_hit", "Top3_hit", "Top5_hit", "Peak_MAPE", "Peak_MAE"):
        if column in per_day.columns:
            summary[column] = float(per_day[column].mean())
        else:
            summary[column] = float("nan")

    # Средний дневной RMSE полезен для сверки с отчётами, где усредняли
    # метрику по дням, а не по всем часам.
    summary["RMSE_mean_daily"] = (
        float(per_day["RMSE"].mean()) if "RMSE" in per_day.columns else float("nan")
    )

    return summary


def monthly_summary(
    frame: pd.DataFrame,
    *,
    date_column: str = DATE_COLUMN,
    hour_column: str | None = HOUR_COLUMN,
    actual_column: str = ACTUAL_COLUMN,
    predicted_column: str = PREDICTED_COLUMN,
) -> pd.DataFrame:
    """Метрики по календарным месяцам."""
    data = frame.copy()
    data[date_column] = pd.to_datetime(data[date_column], errors="coerce")
    data = data.dropna(subset=[date_column])
    data["month"] = data[date_column].dt.to_period("M").astype(str)

    rows = []
    for month, group in data.groupby("month", sort=True):
        per_day, summary = evaluate_frame(
            group,
            date_column=date_column,
            hour_column=hour_column,
            actual_column=actual_column,
            predicted_column=predicted_column,
        )
        summary["month"] = month
        rows.append(summary)

    return pd.DataFrame(rows)


def _round_numeric(frame: pd.DataFrame, digits: int = 4) -> pd.DataFrame:
    result = frame.copy()
    numeric = result.select_dtypes(include=[np.number]).columns
    result[numeric] = result[numeric].round(digits)
    return result


def save_artifacts(
    predictions: pd.DataFrame,
    *,
    output_dir: str | Path,
    region: str = "",
    approach: str = "local",
    slug: str | None = None,
    date_column: str = DATE_COLUMN,
    hour_column: str | None = HOUR_COLUMN,
    actual_column: str = ACTUAL_COLUMN,
    predicted_column: str = PREDICTED_COLUMN,
    make_plots: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float], pd.DataFrame]:
    """Сохраняет predictions, дневные/сводные/месячные метрики и графики.

    ``slug`` включает единую схему имён ``<уровень>_<метод>_<период>``,
    например ``hourly_local_wf_2026-01_2026-09.csv``. Если ``slug`` не задан,
    используются исторические имена (``predictions.csv`` и т. д.).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    per_day, summary = evaluate_frame(
        predictions,
        date_column=date_column,
        hour_column=hour_column,
        actual_column=actual_column,
        predicted_column=predicted_column,
    )
    monthly = monthly_summary(
        predictions,
        date_column=date_column,
        hour_column=hour_column,
        actual_column=actual_column,
        predicted_column=predicted_column,
    )

    summary_row = {
        "period_start": summary["period_start"],
        "period_end": summary["period_end"],
        "region": region,
        "approach": approach,
        **{
            key: summary[key]
            for key in SUMMARY_COLUMNS
            if key not in {"period_start", "period_end", "region", "approach"}
        },
    }
    summary_frame = pd.DataFrame([summary_row], columns=SUMMARY_COLUMNS)

    if slug:
        period = f"{summary['period_start'][:7]}_{summary['period_end'][:7]}"
        tag = f"{slug}_{period}"
        names = {
            "predictions": f"hourly_{tag}.csv",
            "per_day": f"daily_{tag}.csv",
            "summary": f"summary_{tag}.csv",
            "monthly": f"monthly_{tag}.csv",
            "readme": f"readme_{tag}.txt",
            "period_plot": f"plot_period_{tag}.png",
            "daily_plot": f"plot_daily_{tag}.png",
            "monthly_plot": f"plot_monthly_{tag}.png",
        }
    else:
        names = {
            "predictions": "predictions.csv",
            "per_day": "forecast_metrics.csv",
            "summary": "metrics.csv",
            "monthly": "monthly_metrics.csv",
            "readme": "summary.txt",
            "period_plot": "actual_vs_predicted.png",
            "daily_plot": "daily_metrics_boxplot.png",
            "monthly_plot": "monthly_metrics.png",
        }

    predictions.to_csv(
        output_dir / names["predictions"], index=False, encoding="utf-8-sig"
    )
    _round_numeric(per_day).to_csv(
        output_dir / names["per_day"], index=False, encoding="utf-8-sig"
    )
    _round_numeric(summary_frame).to_csv(
        output_dir / names["summary"], index=False, encoding="utf-8-sig"
    )
    _round_numeric(monthly).to_csv(
        output_dir / names["monthly"], index=False, encoding="utf-8-sig"
    )

    lines = [
        "ИТОГОВЫЕ МЕТРИКИ",
        "=" * 70,
        f"Период: {summary['period_start']} — {summary['period_end']}",
        f"Регион: {region}",
        f"Подход: {approach}",
        f"Оценено дней: {summary['n_days']}",
        f"Часовых наблюдений: {summary['n_hours']}",
        "",
        "Основные метрики (по всем часам периода):",
        f"MAE:   {summary['MAE']:.4f} МВт·ч",
        f"RMSE:  {summary['RMSE']:.4f} МВт·ч",
        f"MAPE:  {summary['MAPE']:.4f} %",
        f"R²:    {summary['R2']:.4f}",
        f"WAPE:  {summary['WAPE']:.4f} %",
        "",
        "Пиковые часы (среднее по дням):",
        f"Top-1 hit:   {summary['Top1_hit']:.4f} %",
        f"Top-3 hit:   {summary['Top3_hit']:.4f} %",
        f"Top-5 hit:   {summary['Top5_hit']:.4f} %",
        f"Peak MAPE:   {summary['Peak_MAPE']:.4f} %",
        f"Peak MAE:    {summary['Peak_MAE']:.4f} МВт·ч",
        "",
        "Справочно:",
        f"Средний дневной RMSE: {summary['RMSE_mean_daily']:.4f} МВт·ч",
        "Top-N hit rate — доля фактических Top-N часов, найденных моделью;",
        "MAPE пиковых часов — MAPE на фактических Top-3 часах каждого дня.",
    ]
    (output_dir / names["readme"]).write_text("\n".join(lines) + "\n", encoding="utf-8")

    if make_plots:
        try:
            plot_actual_vs_predicted(
                predictions,
                output_dir / names["period_plot"],
                date_column=date_column,
                hour_column=hour_column or HOUR_COLUMN,
                actual_column=actual_column,
                predicted_column=predicted_column,
            )
            plot_daily_boxplots(per_day, output_dir / names["daily_plot"])
            plot_monthly(monthly, output_dir / names["monthly_plot"])
        except Exception as error:  # графики не должны ломать расчёт метрик
            print(f"Не удалось построить графики: {error}")

    return per_day, summary_frame, summary, monthly


def plot_actual_vs_predicted(
    frame: pd.DataFrame,
    path: str | Path,
    *,
    date_column: str = DATE_COLUMN,
    hour_column: str = HOUR_COLUMN,
    actual_column: str = ACTUAL_COLUMN,
    predicted_column: str = PREDICTED_COLUMN,
    last_days: int = 14,
) -> None:
    """Полный период (среднесуточно) и последние дни (почасово)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = frame.copy()
    data[date_column] = pd.to_datetime(data[date_column], errors="coerce")
    data = data.dropna(subset=[date_column]).sort_values([date_column, hour_column])

    fig, axes = plt.subplots(2, 1, figsize=(15, 10))

    daily = data.groupby(date_column)[[actual_column, predicted_column]].mean()
    axes[0].plot(daily.index, daily[actual_column], label="Факт", linewidth=1.2)
    axes[0].plot(daily.index, daily[predicted_column], label="Прогноз CNN", linewidth=1.2)
    axes[0].set_title("Среднесуточное потребление: факт и прогноз CNN")
    axes[0].set_ylabel("МВт·ч")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    recent_dates = sorted(data[date_column].unique())[-last_days:]
    recent = data[data[date_column].isin(recent_dates)]
    axes[1].plot(
        recent[date_column] + pd.to_timedelta(recent[hour_column], unit="h"),
        recent[actual_column],
        label="Факт",
        linewidth=1.2,
    )
    axes[1].plot(
        recent[date_column] + pd.to_timedelta(recent[hour_column], unit="h"),
        recent[predicted_column],
        label="Прогноз CNN",
        linewidth=1.2,
    )
    axes[1].set_title(f"Последние {len(recent_dates)} дней: почасовое сравнение")
    axes[1].set_ylabel("МВт·ч")
    axes[1].set_xlabel("Дата")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_daily_boxplots(per_day: pd.DataFrame, path: str | Path) -> None:
    """Box-plot дневных метрик."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [
        column
        for column in ("MAE", "RMSE", "MAPE", "Top3_hit", "Peak_MAPE")
        if column in per_day.columns
    ]
    if not metrics:
        return

    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 5))
    if len(metrics) == 1:
        axes = [axes]

    for axis, metric in zip(axes, metrics):
        values = per_day[metric].dropna()
        axis.boxplot(values)
        axis.set_title(f"Дневная {metric}")
        axis.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_monthly(monthly: pd.DataFrame, path: str | Path) -> None:
    """Динамика MAPE и Top-3 hit по месяцам."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if monthly.empty:
        return

    fig, axis = plt.subplots(figsize=(12, 5))
    axis.plot(monthly["month"], monthly["MAPE"], marker="o", label="MAPE, %")
    axis.plot(monthly["month"], monthly["Top3_hit"], marker="s", label="Top-3 hit, %")
    axis.set_title("Качество CNN по месяцам")
    axis.set_ylabel("%")
    axis.grid(True, alpha=0.3)
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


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
