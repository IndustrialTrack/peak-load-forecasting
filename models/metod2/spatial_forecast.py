"""Суточный прогноз для Челябинской области с учётом соседних регионов."""

from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from multiprocessing import get_context

import numpy as np
import pandas as pd

from lib.preprocessing import add_calendar
from lib.split import FORECAST_START, ONE_DAY, TRAIN_START, split_history

from .data import REGION, REGIONS, load_data
from .forecast import EXOG, RESULTS, build_forecaster

ID_TIME = ["unique_id", "ds"]
TARGET = [*ID_TIME, "y"]
FEATURES = [*EXOG, "neighbor_lag24", "neighbor_lag168", "neighbor_change"]
ONE_HOUR = pd.Timedelta(hours=1)


def add_peer_features(data, peer_load):
    peers = peer_load.columns
    training_means = peer_load.loc[peer_load.index < FORECAST_START].mean()
    normalized = peer_load.div(training_means)
    lat, lon = np.radians(REGIONS[REGION][1:])
    peer_lat, peer_lon = np.radians([REGIONS[name][1:] for name in peers]).T
    haversine = np.sin((peer_lat - lat) / 2) ** 2
    haversine += np.cos(lat) * np.cos(peer_lat) * np.sin((peer_lon - lon) / 2) ** 2
    distance = 2 * 6371 * np.arcsin(np.sqrt(haversine))
    weights = pd.Series(1 / distance, index=peers)
    weights /= weights.sum()
    weighted_load = normalized.mul(weights).sum(axis=1, min_count=len(peers))

    data = data.copy()
    data["neighbor_lag24"] = data.ds.map(weighted_load.shift(24))
    data["neighbor_lag168"] = data.ds.map(weighted_load.shift(168))
    data["neighbor_change"] = data.neighbor_lag24 - data.neighbor_lag168
    return data


def predict_days(data, days):
    """Переобучает модель перед каждым суточным прогнозом на всей доступной истории."""
    future_columns = ID_TIME + FEATURES
    train_columns = TARGET + FEATURES
    forecasts = []
    for day in days:
        history, future = split_history(data, day, day + ONE_DAY)
        model = build_forecaster("extended_400")
        model.models["forecast"].set_params(n_jobs=1)
        model.fit(history[train_columns], static_features=[])
        predicted = model.predict(len(future), X_df=future[future_columns])
        forecasts.append(predicted.set_index("ds").forecast)

    print(f"Прогноз готов за {days[0].date()} — {days[-1].date()}", flush=True)
    return pd.concat(forecasts)


def main():
    local_forecast = pd.read_csv(
        RESULTS / "local_2026.csv", usecols=["ds", "y_pred"], parse_dates=["ds"],
    ).rename(columns={"y_pred": "local_y_pred"})
    target = load_data()
    peer_series = {
        name: load_data(name)
        for name in REGIONS
        if name != REGION
    }
    target_last = target.loc[target.observed.notna(), "ds"].max()
    peer_last = pd.Series({
        name: frame.loc[frame.observed.notna(), "ds"].max()
        for name, frame in peer_series.items()
    }).min(skipna=False)
    if pd.isna(target_last) or pd.isna(peer_last):
        raise ValueError("Для сравнения нужны фактические данные Челябинской области и всех соседних регионов")

    # Для прогноза нужны факты Челябинской области и история соседей за предыдущие сутки.
    stop = min((target_last + ONE_HOUR).normalize(), (peer_last + ONE_HOUR).normalize() + ONE_DAY)
    if stop <= FORECAST_START:
        raise ValueError("Нет общего периода за 2026 год для сравнения")

    output = target.loc[target.ds.ge(FORECAST_START) & target.ds.lt(stop), ["ds", "observed"]]
    output = output.rename(columns={"observed": "y"}).merge(local_forecast, on="ds", how="left", validate="one_to_one")
    if not np.isfinite(output.local_y_pred).all():
        raise ValueError("В файле первой задачи нет локальных прогнозов за весь период сравнения")

    peers = pd.DataFrame({name: frame.set_index("ds").y for name, frame in peer_series.items()})
    data = add_peer_features(add_calendar(target, range(TRAIN_START.year, stop.year + 1)), peers)
    days = pd.date_range(FORECAST_START, stop, freq="D", inclusive="left")
    months = [days[days.to_period("M") == month] for month in days.to_period("M").unique()]
    print(f"Общий период: {FORECAST_START.date()} — {(stop - pd.Timedelta(days=1)).date()}", flush=True)
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        spatial = pd.concat(list(pool.map(predict_days, repeat(data), months)))
    output["spatial_y_pred"] = output.ds.map(spatial)
    if not np.isfinite(output.spatial_y_pred).all():
        raise ValueError("Получен неполный пространственный прогноз")

    output.insert(0, "region", REGION)
    output.to_csv(RESULTS / "spatial_2026.csv", index=False)


if __name__ == "__main__":
    main()
