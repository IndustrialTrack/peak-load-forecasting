"""SARIMA baseline без календарных признаков.

Историческая базовая линия метода ``models/metod3`` (вариант ``baseline``).
Использует единые ``lib.preprocessing``, ``lib.split``, ``lib.metrics``.

Запуск из корня репозитория:

    python models/metod3/sarima_baseline.py
"""

from __future__ import annotations

import gc
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pmdarima as pm
import seaborn as sns
from statsmodels.tsa.statespace.sarimax import SARIMAX

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for _path in (ROOT, HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

try:  # общий lib команды
    from lib.metrics import evaluate_forecast, metrics_to_row  # noqa: E402
    from lib.preprocessing import load_series  # noqa: E402
    from lib.split import (  # noqa: E402
        HISTORY_WINDOW_HOURS,
        SEASONALITY_M,
        iter_forecast_steps,
        train_test_split,
    )
except ImportError:  # у lib в репозитории другой API — берём копию из _lib
    from _lib.metrics import evaluate_forecast, metrics_to_row  # noqa: E402
    from _lib.preprocessing import load_series  # noqa: E402
    from _lib.split import (  # noqa: E402
        HISTORY_WINDOW_HOURS,
        SEASONALITY_M,
        iter_forecast_steps,
        train_test_split,
    )

warnings.filterwarnings("ignore")

RAW_PATH = ROOT / "data" / "raw" / "electricity_75.csv"
RESULTS_DIR = ROOT / "models" / "metod3" / "results"
CACHE_FILE = ROOT / "models" / "metod3" / "sarima_params_cache.json"

FORECAST_STEP = 24
N_SIMULATIONS = 10_000
PARAMS_LOOKBACK_DAYS = 14


def get_sarima_order(train_series: pd.Series, region_name: str):
    if CACHE_FILE.exists():
        cache = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    else:
        cache = {}

    if region_name in cache:
        order = tuple(cache[region_name]["order"])
        seasonal_order = tuple(cache[region_name]["seasonal_order"])
        print(f"[{region_name}] параметры из кеша: {order} x {seasonal_order}")
        return order, seasonal_order

    auto_model = pm.auto_arima(
        train_series.iloc[-(24 * PARAMS_LOOKBACK_DAYS):],
        m=SEASONALITY_M,
        seasonal=True,
        d=0,
        D=1,
        max_p=3,
        max_q=3,
        max_P=1,
        max_Q=1,
        stepwise=True,
        trace=False,
        error_action="ignore",
        suppress_warnings=True,
    )
    order = tuple(auto_model.order)
    seasonal_order = tuple(auto_model.seasonal_order)
    cache[region_name] = {"order": list(order), "seasonal_order": list(seasonal_order)}
    CACHE_FILE.write_text(
        json.dumps(cache, ensure_ascii=False, indent=4), encoding="utf-8"
    )
    print(f"[{region_name}] подобраны параметры: {order} x {seasonal_order}")
    return order, seasonal_order


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    series, region_name = load_series(RAW_PATH)
    split = train_test_split(series)
    train = split.train
    test_actual = split.test_actual
    test_index = split.test_index

    order, seasonal_order = get_sarima_order(train, region_name)
    model = SARIMAX(
        train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    result = model.fit(disp=False)

    records: list[dict[str, object]] = []
    peak_pred_x: list[pd.Timestamp] = []
    peak_pred_y: list[float] = []
    peak_act_x: list[pd.Timestamp] = []
    peak_act_y: list[float] = []

    for step_number, step_index in enumerate(
        iter_forecast_steps(test_index, FORECAST_STEP), start=1
    ):
        if step_number % 30 == 0:
            print(f"[{region_name}] обработано {step_number} суток из 365")

        n_steps = len(step_index)
        forecast_obj = result.get_forecast(steps=n_steps)
        pred_mean = pd.Series(forecast_obj.predicted_mean.values, index=step_index)
        pred_se = np.clip(forecast_obj.se_mean.values, 1e-6, None)

        sims = np.random.normal(
            loc=pred_mean.to_numpy(),
            scale=pred_se,
            size=(N_SIMULATIONS, n_steps),
        )
        top3_idx = np.argsort(sims, axis=1)[:, -3:]
        prob_scores = np.bincount(top3_idx.ravel(), minlength=n_steps) / N_SIMULATIONS

        top3_pred_idx = np.argsort(prob_scores)[-3:][::-1]
        for idx in top3_pred_idx:
            peak_pred_x.append(step_index[idx])
            peak_pred_y.append(float(pred_mean.iloc[idx]))

        actual_chunk = test_actual.loc[step_index]
        has_real_fact = bool(actual_chunk.notna().all())
        if has_real_fact:
            top3_actual_idx = np.argsort(actual_chunk.to_numpy(dtype=float))[-3:][::-1]
            for idx in top3_actual_idx:
                peak_act_x.append(step_index[idx])
                peak_act_y.append(float(actual_chunk.iloc[idx]))
            assimilate_chunk = actual_chunk
        else:
            assimilate_chunk = pred_mean

        for hour_idx, timestamp in enumerate(step_index):
            records.append(
                {
                    "datetime": timestamp,
                    "date": timestamp.strftime("%Y-%m-%d"),
                    "hour": timestamp.hour,
                    "region": region_name,
                    "forecast_mw": float(pred_mean.iloc[hour_idx]),
                    "actual_mw": (
                        float(actual_chunk.iloc[hour_idx])
                        if has_real_fact
                        else np.nan
                    ),
                    "prob_top3": float(prob_scores[hour_idx]),
                    "is_actual": has_real_fact,
                }
            )

        result = result.extend(assimilate_chunk, fit_kwargs={"low_memory": True})
        gc.collect()

    forecast_df = pd.DataFrame(records)
    forecast_path = RESULTS_DIR / "forecast_2026_baseline_hourly.csv"
    forecast_df.to_csv(forecast_path, index=False, encoding="utf-8-sig")

    metrics = evaluate_forecast(forecast_df, train_series=train, m=SEASONALITY_M)
    print("\nМетрики baseline-варианта:")
    for key, value in metrics_to_row(metrics).items():
        safe_key = key.replace("²", "2").replace("·", "*")
        print(f"  {safe_key}: {value}")

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(15, 6))
    y_pred_all = pd.Series(
        forecast_df["forecast_mw"].to_numpy(),
        index=pd.to_datetime(forecast_df["datetime"]),
    )
    ax.plot(
        y_pred_all.index,
        y_pred_all.values,
        label="Прогноз SARIMA (2026, D+1)",
        color="#d62728",
        linewidth=1.4,
    )
    valid = forecast_df["actual_mw"].notna()
    if valid.any():
        ax.plot(
            pd.to_datetime(forecast_df.loc[valid, "datetime"]),
            forecast_df.loc[valid, "actual_mw"].values,
            label="Факт (доступные записи 2026)",
            color="#2ca02c",
            linewidth=1.2,
            alpha=0.85,
        )
        ax.scatter(
            peak_act_x,
            peak_act_y,
            color="blue",
            edgecolor="white",
            s=60,
            marker="o",
            zorder=4,
            label="Фактические Top-3 пика",
        )
    ax.scatter(
        peak_pred_x,
        peak_pred_y,
        color="gold",
        edgecolor="black",
        s=80,
        marker="*",
        zorder=5,
        label="Прогнозируемые Top-3 пика",
    )
    ax.set_title(
        f"Посуточный прогноз SARIMA на 2026 год: {region_name}\n"
        f"MAPE: {metrics['mape']:.2f}% | Top-3: {metrics['top3']:.1f}%",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Дата", fontsize=11)
    ax.set_ylabel("Потребление (МВт*ч)", fontsize=11)
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "forecast_2026_baseline.png", dpi=300)
    plt.close(fig)

    print(f"\nПрогноз сохранён: {forecast_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
