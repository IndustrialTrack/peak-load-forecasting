"""Единый расчёт метрик по сохранённым прогнозам метода 3.

Запуск из корня репозитория:

    python models/metod3/evaluate.py

Скрипт пересчитывает MAE/RMSE/MAPE/R²/MASE, Top-1/3/5 и MAPE пиковых
часов через ``lib/metrics.py`` и пишет:

* ``results/metrics.csv`` — главная таблица для ``RESULTS.md``;
* ``results/metrics_by_month.csv`` — метрики по месяцам для отчёта.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for _path in (ROOT, HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

try:  # общий lib команды
    from lib.metrics import evaluate_by_month, evaluate_forecast  # noqa: E402
    from lib.preprocessing import load_series  # noqa: E402
    from lib.split import SEASONALITY_M, train_test_split  # noqa: E402
except ImportError:  # у lib в репозитории другой API — берём копию из _lib
    from _lib.metrics import evaluate_by_month, evaluate_forecast  # noqa: E402
    from _lib.preprocessing import load_series  # noqa: E402
    from _lib.split import SEASONALITY_M, train_test_split  # noqa: E402

RAW_PATH = ROOT / "data" / "raw" / "electricity_75.csv"
RESULTS_DIR = ROOT / "models" / "metod3" / "results"

PARTICIPANT = "Участник 3"

MODELS = [
    {
        "model": "SARIMA (baseline)",
        "variant": "baseline",
        "forecast": RESULTS_DIR / "forecast_2026_baseline_hourly.csv",
    },
    {
        "model": "SARIMAX + календарь (improved)",
        "variant": "improved",
        "forecast": RESULTS_DIR / "forecast_2026_improved_hourly.csv",
    },
]

SUMMARY_COLUMNS = [
    "model",
    "variant",
    "participant",
    "region",
    "period",
    "evaluated_hours",
    "evaluated_days",
    "MAE_MWh",
    "MSE",
    "RMSE_MWh",
    "MASE",
    "MAPE_pct",
    "R2",
    "Top1_pct",
    "Top3_pct",
    "Top5_pct",
    "PeakMAPE_pct",
    "forecast_file",
]


def _period_label(df: pd.DataFrame) -> str:
    actual_dates = pd.to_datetime(df.loc[df["actual_mw"].notna(), "date"])
    if actual_dates.empty:
        return "нет фактических данных"
    return f"{actual_dates.min():%Y-%m-%d} — {actual_dates.max():%Y-%m-%d}"


def _save_comparison_plot(
    summary: pd.DataFrame,
    monthly: pd.DataFrame,
    out_path: Path,
) -> None:
    """Два графика: итоговые MAE/RMSE и MAE по месяцам."""
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 5))

    labels = summary["variant"].tolist()
    x = range(len(labels))
    width = 0.38
    ax_left.bar(
        [value - width / 2 for value in x],
        summary["MAE_MWh"],
        width,
        label="MAE",
        color="#d62728",
    )
    ax_left.bar(
        [value + width / 2 for value in x],
        summary["RMSE_MWh"],
        width,
        label="RMSE",
        color="#1f77b4",
    )
    ax_left.set_xticks(list(x))
    ax_left.set_xticklabels(labels)
    ax_left.set_ylabel("MWh")
    ax_left.set_title("Overall error")
    ax_left.legend()
    ax_left.grid(axis="y", alpha=0.3)

    for variant, group in monthly.groupby("variant", sort=False):
        ax_right.plot(
            group["month"],
            group["mae"],
            marker="o",
            linewidth=1.8,
            label=variant,
        )
    ax_right.set_title("MAE by month")
    ax_right.set_ylabel("MAE, MWh")
    ax_right.tick_params(axis="x", rotation=45)
    ax_right.legend()
    ax_right.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    if not RAW_PATH.exists():
        raise SystemExit(f"Не найден сырой файл: {RAW_PATH}")

    series, region_name = load_series(RAW_PATH)
    split = train_test_split(series)
    train = split.train

    summary_rows: list[dict[str, object]] = []
    monthly_frames: list[pd.DataFrame] = []

    for spec in MODELS:
        forecast_path: Path = spec["forecast"]
        if not forecast_path.exists():
            raise SystemExit(
                f"Не найден прогноз {forecast_path}. "
                "Сначала запустите sarima_baseline.py / sarima_calendar.py."
            )

        forecast = pd.read_csv(forecast_path, encoding="utf-8-sig")
        metrics = evaluate_forecast(
            forecast, train_series=train, m=SEASONALITY_M
        )

        summary_rows.append(
            {
                "model": spec["model"],
                "variant": spec["variant"],
                "participant": PARTICIPANT,
                "region": region_name,
                "period": _period_label(forecast),
                "evaluated_hours": metrics["n_obs"],
                "evaluated_days": metrics["n_days"],
                "MAE_MWh": round(metrics["mae"], 4),
                "MSE": round(metrics["mse"], 4),
                "RMSE_MWh": round(metrics["rmse"], 4),
                "MASE": round(metrics["mase"], 4),
                "MAPE_pct": round(metrics["mape"], 4),
                "R2": round(metrics["r2"], 4),
                "Top1_pct": round(metrics["top1"], 2),
                "Top3_pct": round(metrics["top3"], 2),
                "Top5_pct": round(metrics["top5"], 2),
                "PeakMAPE_pct": round(metrics["peak_mape"], 4),
                "forecast_file": forecast_path.relative_to(ROOT).as_posix(),
            }
        )

        monthly = evaluate_by_month(
            forecast, train_series=train, m=SEASONALITY_M
        )
        monthly = monthly[monthly["n_obs"] > 0].reset_index(drop=True)
        monthly.insert(0, "variant", spec["variant"])
        monthly.insert(0, "model", spec["model"])
        monthly_frames.append(monthly)
        print(
            f"[{spec['variant']}] MAE={metrics['mae']:.2f}, "
            f"MAPE={metrics['mape']:.2f}%, R2={metrics['r2']:.3f}, "
            f"Top-1={metrics['top1']:.1f}%, Top-3={metrics['top3']:.1f}%, "
            f"Top-5={metrics['top5']:.1f}%, peak MAPE={metrics['peak_mape']:.2f}%"
        )

    summary = pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS)
    summary_path = RESULTS_DIR / "metrics.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    monthly_all = pd.concat(monthly_frames, ignore_index=True)
    monthly_path = RESULTS_DIR / "metrics_by_month.csv"
    monthly_all.to_csv(monthly_path, index=False, encoding="utf-8-sig")

    plot_path = RESULTS_DIR / "metrics_comparison.png"
    _save_comparison_plot(summary, monthly_all, plot_path)

    print(f"\nСводка: {summary_path.relative_to(ROOT)}")
    print(f"По месяцам: {monthly_path.relative_to(ROOT)}")
    print(f"График: {plot_path.relative_to(ROOT)}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
