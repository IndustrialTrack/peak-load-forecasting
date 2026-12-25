"""SARIMA/SARIMAX + календарные признаки + Monte-Carlo Top-3.

Канонический метод ``models/metod3`` (вариант ``improved``).
Использует единые модули ``lib.preprocessing``, ``lib.split`` и ``lib.metrics``.

Запуск из корня репозитория (долго, полный год walk-forward):

    python models/metod3/sarima_calendar.py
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
        TRAIN_END,
        TRAIN_START,
        train_test_split,
        iter_forecast_steps,
    )
except ImportError:  # у lib в репозитории другой API — берём копию из _lib
    from _lib.metrics import evaluate_forecast, metrics_to_row  # noqa: E402
    from _lib.preprocessing import load_series  # noqa: E402
    from _lib.split import (  # noqa: E402
        HISTORY_WINDOW_HOURS,
        SEASONALITY_M,
        TRAIN_END,
        TRAIN_START,
        train_test_split,
        iter_forecast_steps,
    )

warnings.filterwarnings("ignore")

RAW_PATH = ROOT / "data" / "raw" / "electricity_75.csv"
RESULTS_DIR = ROOT / "models" / "metod3" / "results"
CACHE_FILE = ROOT / "models" / "metod3" / "sarimax_calendar_params_cache.json"

FORECAST_STEP = 24
N_SIMULATIONS = 10_000
PARAMS_LOOKBACK_DAYS = 28


def build_calendar_exog(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Календарные признаки: выходной и one-hot дня недели (база — пн)."""
    dow = index.dayofweek
    exog = pd.DataFrame(index=index)
    exog["is_weekend"] = (dow >= 5).astype(float)
    for day in range(1, 7):
        exog[f"dow_{day}"] = (dow == day).astype(float)
    return exog


def get_sarimax_order(
    train_series: pd.Series,
    train_exog: pd.DataFrame,
    cache_key: str,
) -> tuple[tuple[int, int, int], tuple[int, int, int, int]]:
    """Берёт порядок из кеша или подбирает auto_arima на хвосте истории."""
    if CACHE_FILE.exists():
        cache = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    else:
        cache = {}

    if cache_key in cache:
        order = tuple(cache[cache_key]["order"])
        seasonal_order = tuple(cache[cache_key]["seasonal_order"])
        print(f"[{cache_key}] параметры из кеша: {order} x {seasonal_order}")
        return order, seasonal_order

    lookback = 24 * PARAMS_LOOKBACK_DAYS
    auto_model = pm.auto_arima(
        train_series.iloc[-lookback:],
        exogenous=train_exog.iloc[-lookback:],
        m=SEASONALITY_M,
        seasonal=True,
        d=None,
        D=1,
        max_d=1,
        max_p=5,
        max_q=3,
        max_P=3,
        start_Q=0,
        max_Q=0,
        stepwise=True,
        trace=True,
        error_action="ignore",
        suppress_warnings=True,
    )
    order = tuple(auto_model.order)
    seasonal_order = tuple(auto_model.seasonal_order)
    cache[cache_key] = {"order": list(order), "seasonal_order": list(seasonal_order)}
    CACHE_FILE.write_text(
        json.dumps(cache, ensure_ascii=False, indent=4), encoding="utf-8"
    )
    print(f"[{cache_key}] подобраны параметры: {order} x {seasonal_order}")
    return order, seasonal_order


def simulate_top3_probabilities(
    forecast_obj,
    pred_mean_values: np.ndarray,
    n_steps: int,
    n_sims: int = N_SIMULATIONS,
) -> np.ndarray:
    """Вероятность попадания часа в Top-3 по сценариям Монте-Карло."""
    sims = None
    try:
        cov = forecast_obj.cov_pred_mean
        if cov is not None and np.shape(cov) == (n_steps, n_steps):
            cov_mat = np.asarray(cov, dtype=float)
            cov_mat = 0.5 * (cov_mat + cov_mat.T) + np.eye(n_steps) * 1e-6
            sims = np.random.multivariate_normal(
                mean=pred_mean_values, cov=cov_mat, size=n_sims
            )
    except Exception:
        sims = None

    if sims is None:
        pred_se = np.clip(
            np.asarray(forecast_obj.se_mean.values, dtype=float), 1e-6, None
        )
        sims = np.random.normal(
            loc=pred_mean_values, scale=pred_se, size=(n_sims, n_steps)
        )

    top3_idx = np.argsort(sims, axis=1)[:, -3:]
    return np.bincount(top3_idx.ravel(), minlength=n_steps) / n_sims


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    series, region_name = load_series(RAW_PATH)
    split = train_test_split(series)
    train = split.train
    test_actual = split.test_actual
    test_index = split.test_index

    exog_train = build_calendar_exog(train.index)
    exog_test = build_calendar_exog(test_index)

    cache_key = f"{region_name}_cal"
    order, seasonal_order = get_sarimax_order(train, exog_train, cache_key)

    base_model = SARIMAX(
        train,
        exog=exog_train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    base_res = base_model.fit(disp=False)
    fitted_params = base_res.params
    del base_model, base_res
    gc.collect()

    history_series = train.iloc[-HISTORY_WINDOW_HOURS:].copy()
    history_exog = exog_train.iloc[-HISTORY_WINDOW_HOURS:].copy()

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
        step_exog = exog_test.loc[step_index]

        step_model = SARIMAX(
            history_series,
            exog=history_exog,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        step_res = step_model.filter(fitted_params)
        forecast_obj = step_res.get_forecast(steps=n_steps, exog=step_exog)
        pred_mean = pd.Series(forecast_obj.predicted_mean.values, index=step_index)

        prob_scores = simulate_top3_probabilities(
            forecast_obj=forecast_obj,
            pred_mean_values=pred_mean.to_numpy(),
            n_steps=n_steps,
        )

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

        history_series = pd.concat([history_series, assimilate_chunk]).iloc[
            -HISTORY_WINDOW_HOURS:
        ]
        history_exog = pd.concat([history_exog, step_exog]).iloc[
            -HISTORY_WINDOW_HOURS:
        ]

    gc.collect()
    forecast_df = pd.DataFrame(records)
    forecast_path = RESULTS_DIR / "forecast_2026_improved_hourly.csv"
    forecast_df.to_csv(forecast_path, index=False, encoding="utf-8-sig")

    metrics = evaluate_forecast(forecast_df, train_series=train, m=SEASONALITY_M)
    print("\nМетрики improved-варианта:")
    for key, value in metrics_to_row(metrics).items():
        safe_key = key.replace("²", "2").replace("·", "*")
        print(f"  {safe_key}: {value}")

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(15, 6))
    y_pred_all = pd.Series(
        forecast_df["forecast_mw"].to_numpy(), index=pd.to_datetime(forecast_df["datetime"])
    )
    ax.plot(
        y_pred_all.index,
        y_pred_all.values,
        label="Прогноз SARIMAX + календарь (2026, D+1)",
        color="#d62728",
        linewidth=1.4,
    )
    valid = forecast_df["actual_mw"].notna()
    if valid.any():
        actual_index = pd.to_datetime(forecast_df.loc[valid, "datetime"])
        ax.plot(
            actual_index,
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
        f"Посуточный прогноз SARIMAX на 2026 год: {region_name}\n"
        f"MAPE: {metrics['mape']:.2f}% | Top-3: {metrics['top3']:.1f}%",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Дата", fontsize=11)
    ax.set_ylabel("Потребление (МВт*ч)", fontsize=11)
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "forecast_2026_improved.png", dpi=300)
    plt.close(fig)

    print(f"\nПрогноз сохранён: {forecast_path.relative_to(ROOT)}")
    print("Метрики для RESULTS.md считает models/metod3/evaluate.py")


if __name__ == "__main__":
    main()
