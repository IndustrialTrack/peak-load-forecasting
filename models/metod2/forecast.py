import argparse
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lightgbm import LGBMRegressor
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean, RollingStd

from lib.metrics import metrics
from lib.preprocessing import add_calendar
from lib.split import FORECAST_START, FORECAST_STOP, ONE_DAY, TRAIN_START, split_history

from .data import REGION, load_data

RESULTS = Path(__file__).resolve().parent / "results"

EXOG = ["is_weekend", "is_holiday", "is_day_off", "is_pre_holiday",
        "is_post_holiday", "days_to_holiday", "days_from_holiday",
        "is_new_year_period", "is_may_holidays"]

BASE_PARAMS = dict(boosting_type="gbdt", objective="regression", n_estimators=200,
                   learning_rate=0.05, num_leaves=31, max_depth=-1,
                   min_child_samples=20, min_child_weight=0.001,
                   min_split_gain=0.0, subsample=1.0, subsample_freq=0,
                   colsample_bytree=1.0, reg_alpha=0.0, reg_lambda=0.0,
                   max_bin=255, subsample_for_bin=200000, random_state=42,
                   n_jobs=2, deterministic=True, force_col_wise=True, verbosity=-1)

CONFIGS = {
    "original": {"params": BASE_PARAMS, "lags": [1, 24, 25, 168, 169],
                 "date_features": ["hour", "dayofweek", "month"], "rolling": False},
    "extended_200": {"params": {**BASE_PARAMS, "min_child_samples": 40, "reg_lambda": 1.0},
                     "lags": [1, 2, 24, 25, 48, 72, 168, 169, 336],
                     "date_features": ["hour", "dayofweek", "month", "dayofyear"], "rolling": True},
    "extended_400": {"params": {**BASE_PARAMS, "n_estimators": 400, "learning_rate": 0.03,
                                  "min_child_samples": 40, "reg_lambda": 1.0},
                     "lags": [1, 2, 24, 25, 48, 72, 168, 169, 336],
                     "date_features": ["hour", "dayofweek", "month", "dayofyear"], "rolling": True},
}

def build_forecaster(name):
    c = CONFIGS[name]
    transforms = {1: [RollingMean(24), RollingMean(168), RollingStd(24)],
                  24: [RollingMean(24)], 168: [RollingMean(24)]} if c["rolling"] else None
    return MLForecast(models={"forecast": LGBMRegressor(**c["params"])}, freq="h",
                      lags=c["lags"], date_features=c["date_features"],
                      lag_transforms=transforms, num_threads=1)

def forecast_period(data, start, stop, mode):
    history, future = split_history(data, start, stop)
    train = history[["unique_id", "ds", "y"] + EXOG]
    model = build_forecaster("extended_400")
    model.fit(train, static_features=[])
    predictions = model.predict(len(future), X_df=future[["unique_id", "ds"] + EXOG])

    actual = future[["ds", "observed"]].rename(columns={"observed": "y"})
    output = actual.merge(
        predictions[["ds", "forecast"]].rename(columns={"forecast": "y_pred"}),
        on="ds", how="left", validate="one_to_one",
    )
    if output.y_pred.isna().any():
        raise ValueError(f"Получен неполный прогноз с {start} до {stop}")
    output["mode"] = mode
    return output


def run_year_ahead():
    data = add_calendar(load_data(), range(TRAIN_START.year, FORECAST_STOP.year))
    print("Однократное обучение на данных по 2025 год и прогноз на весь 2026 год", flush=True)
    output = forecast_period(data, FORECAST_START, FORECAST_STOP, "year_ahead_2026")
    output.to_csv(RESULTS / "year_ahead_2026.csv", index=False)


def save_forecast_plot(output, last_actual):
    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(output.ds, output.y, label="Факт", linewidth=0.8)
    ax.plot(output.ds, output.y_pred, label="Прогноз", linewidth=0.8)
    ax.axvline(last_actual, color="darkred", linestyle="--", label="Последний доступный факт")
    ax.set(title=f"{REGION}: факт и прогноз за 2026 год", xlabel="Дата", ylabel="МВт·ч")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "forecast.png", dpi=140)
    plt.close(fig)


def save_errors_plot(observed):
    daily = pd.DataFrame([
        {"date": day, **metrics(g.y, g.y_pred)}
        for day, g in observed.groupby(observed.ds.dt.normalize())
    ])
    labels = {
        "MAE": "MAE, МВт·ч",
        "RMSE": "RMSE, МВт·ч",
        "WAPE_pct": "WAPE, %",
        "MAPE_pct": "MAPE, %",
    }
    fig, axes = plt.subplots(2, 2, figsize=(15, 7), sharex=True, layout="constrained")
    for ax, (column, label) in zip(axes.flat, labels.items()):
        ax.plot(daily.date, daily[column], color="steelblue", linewidth=1)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    fig.suptitle(f"Ошибки почасового прогноза по дням — {REGION}")
    fig.supxlabel("Дата")
    fig.savefig(RESULTS / "errors.png", dpi=140)
    plt.close(fig)


def main():
    data = add_calendar(load_data(), range(TRAIN_START.year, FORECAST_STOP.year))
    last_actual = data.loc[data.observed.notna(), "ds"].max()
    if pd.isna(last_actual) or last_actual < FORECAST_START:
        raise ValueError("В исходных данных нет фактических наблюдений за 2026 год")

    days = pd.date_range(FORECAST_START, last_actual.normalize(), freq="D")
    result = []
    for i, day in enumerate(days, 1):
        result.append(forecast_period(data, day, day + ONE_DAY, "forecast_with_actual_2026"))
        if i == 1 or i % 20 == 0 or i == len(days):
            print(f"[{i}/{len(days)}] Прогноз за {day.date()} готов", flush=True)

    recursive_start = days[-1] + ONE_DAY
    if recursive_start < FORECAST_STOP:
        print(f"Рекурсивный прогноз с {recursive_start.date()} до конца года", flush=True)
        after_last_actual = last_actual + pd.Timedelta(hours=1)
        recursive = forecast_period(data, after_last_actual, FORECAST_STOP, "recursive_without_actual_2026")
        result.append(recursive.loc[recursive.ds.ge(recursive_start)])

    output = pd.concat(result, ignore_index=True)
    observed = output.loc[output.y.notna()]
    output.to_csv(RESULTS / "local_2026.csv", index=False)
    save_forecast_plot(output, last_actual)
    save_errors_plot(observed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Прогноз потребления Челябинской области")
    parser.add_argument(
        "--year-ahead", action="store_true",
        help="однократное обучение и прогноз на весь год",
    )
    if parser.parse_args().year_ahead:
        run_year_ahead()
    else:
        main()
