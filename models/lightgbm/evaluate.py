"""Сводные метрики сохранённых прогнозов LightGBM за 2026 год."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lib.metrics import daily_peak_results, metrics, peak_metrics
from lib.split import FORECAST_START

from .data import REGION, load_data
from .forecast import RESULTS

MODES = {
    "year_ahead": ("year_ahead_2026.csv", "y_pred", "Прогноз сразу на год"),
    "local": ("local_2026.csv", "y_pred", "Локальный прогноз с суточным переобучением"),
    "spatial": ("spatial_2026.csv", "spatial_y_pred", "Пространственный прогноз с суточным переобучением"),
}


def read_predictions():
    target = load_data().loc[lambda data: data.ds.ge(FORECAST_START)].set_index("ds")
    frame = target[["observed"]].rename(columns={"observed": "y"})
    for mode, (filename, column, _) in MODES.items():
        forecast = pd.read_csv(RESULTS / filename, parse_dates=["ds"]).set_index("ds", verify_integrity=True)
        if not forecast.index.isin(frame.index).all():
            raise ValueError(f"{filename}: часы за пределами 2026 года")
        if not np.allclose(forecast.y, frame.y.reindex(forecast.index), equal_nan=True, rtol=0, atol=0):
            raise ValueError(f"{filename}: факты отличаются от очищенного ряда")
        frame[mode] = forecast[column]
    return frame.reset_index()


def score(frame, daily, modes, period):
    rows = []
    for mode in modes:
        scored = frame[["ds", "y", mode]].rename(columns={mode: "y_pred"})
        start, end = scored.ds.min(), scored.ds.max()
        peaks = daily.loc[daily["mode"].eq(mode) & daily.date.between(start, end)]
        rows.append({
            "mode": mode,
            "region": REGION,
            "period": period,
            "start": start,
            "end": end,
            **metrics(scored.y, scored.y_pred),
            **peak_metrics(peaks),
        })
    return rows


def plot_top3(monthly):
    fig, ax = plt.subplots(figsize=(12, 4.8), layout="constrained")
    for mode, (_, _, label) in MODES.items():
        rows = monthly.loc[monthly["mode"].eq(mode)]
        ax.plot(rows.period, rows.top3_pct, marker="o", label=label)
    ax.set(title="Три пиковых часа Челябинской области на общем периоде",
           xlabel="Месяц 2026 года (сентябрь по 19-е)", ylabel="Top-3, %")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(RESULTS / "top3_by_month.png", dpi=150)
    plt.close(fig)


def main():
    frame = read_predictions()
    # Пространственный прогноз задаёт общий период для трёх режимов.
    common = frame.loc[frame.ds.le(frame.loc[frame.spatial.notna(), "ds"].max())]
    if common.empty or len(common) % 24:
        raise ValueError("Для сводной оценки нужен общий период в полных сутках")
    local = frame.loc[frame.y.notna()]
    daily_rows = []
    for mode in MODES:
        hours = common if mode == "spatial" else local
        scored = hours[["ds", "y", mode]].rename(columns={mode: "y_pred"})
        if not np.isfinite(scored[["y", "y_pred"]]).all().all():
            raise ValueError(f"Есть пропуски в оценке режима {mode}")
        daily_rows.append(daily_peak_results(scored).assign(mode=mode))
    daily = pd.concat(daily_rows, ignore_index=True)
    overall = score(common, daily, MODES, "common")
    task1 = score(local, daily, ("year_ahead", "local"), "task1")
    monthly = pd.DataFrame([
        row
        for month, hours in common.groupby(common.ds.dt.to_period("M"))
        for row in score(hours, daily, MODES, str(month))
    ])
    pd.DataFrame(overall + task1).to_csv(RESULTS / "metrics.csv", index=False, float_format="%.8f")
    monthly.to_csv(RESULTS / "monthly_metrics.csv", index=False, float_format="%.8f")
    daily[["mode", "date", "actual_top3", "predicted_top3", "top1_hits", "top3_hits", "top5_hits"]].to_csv(
        RESULTS / "daily_peaks.csv", index=False,
    )
    plot_top3(monthly)


if __name__ == "__main__":
    main()
