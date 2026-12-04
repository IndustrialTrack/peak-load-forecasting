"""Единый train/test split и генерация скользящего окна (Задача 1).

Протокол:
* обучение — вся история строго до 00:00 прогнозируемого дня;
* прогноз — 24 часа прогнозируемого дня;
* тест — 2026 год (фактически доступный период данных);
* переобучение — ежедневное, с расширяющимся окном истории.

Все методы должны использовать эти константы и функции, чтобы периоды
обучения/тестирования совпадали.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import pandas as pd

# Общий горизонт и окно истории для суточного прогноза.
WINDOW_SIZE = 168
FORECAST_HORIZON = 24

# Единый протокол проекта.
TRAIN_START = pd.Timestamp("2022-01-01 00:00:00")
TEST_START = pd.Timestamp("2026-01-01 00:00:00")
TEST_END = pd.Timestamp("2026-12-31 23:00:00")
# Фактические данные в репозитории заканчиваются 2026-09-27, поэтому
# полный год оценить нельзя; доступный период определяется автоматически.


@dataclass(frozen=True)
class ForecastDay:
    """Один день скользящего прогноза и доступная перед ним история."""

    date: pd.Timestamp
    history: pd.Series
    actual: pd.Series


def train_test_bounds(
    series: pd.Series,
    *,
    train_start: pd.Timestamp | str = TRAIN_START,
    test_start: pd.Timestamp | str = TEST_START,
    test_end: pd.Timestamp | str = TEST_END,
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """Возвращает (начало истории, начало теста, конец теста, конец данных)."""
    train_start = pd.Timestamp(train_start)
    test_start = pd.Timestamp(test_start)
    test_end = pd.Timestamp(test_end)

    actual_start = max(train_start, series.index.min())
    actual_end = min(test_end, series.index.max())

    if actual_start >= test_start:
        raise ValueError("Нет исторических данных до начала тестового периода")

    return actual_start, test_start, test_end, actual_end


def history_before(
    series: pd.Series,
    forecast_date: pd.Timestamp | str,
    *,
    window_size: int | None = None,
) -> pd.Series:
    """История строго до 00:00 прогнозируемого дня."""
    forecast_date = pd.Timestamp(forecast_date).normalize()
    history = series.loc[: forecast_date - pd.Timedelta(hours=1)]
    history = history.dropna()
    if window_size is not None:
        history = history.iloc[-window_size:]
    return history


def actual_day(
    series: pd.Series,
    forecast_date: pd.Timestamp | str,
    *,
    horizon: int = FORECAST_HORIZON,
) -> pd.Series:
    """Фактические значения на прогнозируемый день (24 часа)."""
    start = pd.Timestamp(forecast_date).normalize()
    end = start + pd.Timedelta(hours=horizon - 1)
    return series.loc[start:end]


def evaluation_dates(
    series: pd.Series,
    *,
    test_start: pd.Timestamp | str = TEST_START,
    test_end: pd.Timestamp | str = TEST_END,
    horizon: int = FORECAST_HORIZON,
) -> list[pd.Timestamp]:
    """Список дней, для которых есть полные 24 фактических часа."""
    start = max(pd.Timestamp(test_start).normalize(), series.index.min().normalize())
    end = min(pd.Timestamp(test_end).normalize(), series.index.max().normalize())

    dates: list[pd.Timestamp] = []
    for day in pd.date_range(start, end, freq="D"):
        values = actual_day(series, day, horizon=horizon)
        if len(values) == horizon and not values.isna().any():
            dates.append(day)
    return dates


def iter_walk_forward(
    series: pd.Series,
    *,
    test_start: pd.Timestamp | str = TEST_START,
    test_end: pd.Timestamp | str = TEST_END,
    window_size: int = WINDOW_SIZE,
    horizon: int = FORECAST_HORIZON,
) -> Iterator[ForecastDay]:
    """Итерирует дни теста, отдавая историю строго до прогнозируемого дня."""
    for day in evaluation_dates(
        series, test_start=test_start, test_end=test_end, horizon=horizon
    ):
        history = history_before(series, day)
        actual = actual_day(series, day, horizon=horizon)
        if len(history) < window_size:
            continue
        yield ForecastDay(date=day, history=history, actual=actual)

# Совместимость с API LightGBM/общего протокола.
FORECAST_START = TEST_START
FORECAST_STOP = pd.Timestamp("2027-01-01 00:00:00")
ONE_DAY = pd.Timedelta(days=1)


def split_history(data, start, stop):
    """Отделяет историю до start и прогнозируемые часы [start, stop)."""
    return data.loc[data.ds.lt(start)], data.loc[data.ds.ge(start) & data.ds.lt(stop)]
