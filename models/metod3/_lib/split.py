"""Единый train/test split и параметры протокола (Задача 1).

Протокол текущей поставки:

* обучение — 2022-01-01 00:00 … 2025-12-31 23:00;
* оценка — 2026-01-01 00:00 … 2026-12-31 23:00;
* прогноз строится окнами по 24 часа (D+1), история скользит вперёд;
* фактические значения для метрик берутся только там, где они есть
  (в выгрузке факт заканчивается 2026-09-27).

Все методы обязаны импортировать эти константы и функции, а не
дублировать разбиение у себя в ноутбуке/скрипте.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import pandas as pd

TRAIN_START = "2022-01-01 00:00:00"
TRAIN_END = "2025-12-31 23:00:00"
TEST_START = "2026-01-01 00:00:00"
TEST_END = "2026-12-31 23:00:00"

SEASONALITY_M = 24
FORECAST_STEP_HOURS = 24
HISTORY_WINDOW_HOURS = 24 * 60
HORIZON_NAME = "2026, почасовой walk-forward (шаг 24 ч)"

PROTOCOL = {
    "train_start": TRAIN_START,
    "train_end": TRAIN_END,
    "test_start": TEST_START,
    "test_end": TEST_END,
    "seasonality_m": SEASONALITY_M,
    "forecast_step_hours": FORECAST_STEP_HOURS,
    "history_window_hours": HISTORY_WINDOW_HOURS,
    "peak_mode": "Top-1 / Top-3 / Top-5 по фактическим пикам каждого полного дня",
}


@dataclass(frozen=True)
class Split:
    """Результат единого разбиения."""

    train: pd.Series
    test_actual: pd.Series
    test_index: pd.DatetimeIndex

    @property
    def evaluation_mask(self) -> pd.Series:
        return self.test_actual.notna()


def train_test_split(
    series: pd.Series,
    *,
    train_start: str = TRAIN_START,
    train_end: str = TRAIN_END,
    test_start: str = TEST_START,
    test_end: str = TEST_END,
) -> Split:
    """Единое разбиение для всех методов.

    ``test_actual`` — ряд на полной сетке тестового года, где факт есть;
    отсутствующие часы остаются ``NaN`` и не попадают в метрики.
    """
    train = series.loc[train_start:train_end].asfreq("h")
    test_index = pd.date_range(start=test_start, end=test_end, freq="h")
    test_actual = series.reindex(test_index).asfreq("h")
    return Split(train=train, test_actual=test_actual, test_index=test_index)


def iter_forecast_steps(
    index: pd.DatetimeIndex,
    step_hours: int = FORECAST_STEP_HOURS,
) -> Iterator[pd.DatetimeIndex]:
    """Идёт по тестовому индексу окнами по 24 часа."""
    for start in range(0, len(index), step_hours):
        chunk = index[start : start + step_hours]
        if len(chunk):
            yield chunk


def evaluation_mask(test_actual: pd.Series) -> pd.Series:
    """Маска часов, по которым можно считать метрики (факт известен)."""
    return test_actual.notna()


def protocol_rows() -> list[dict[str, object]]:
    """Представление протокола в виде таблицы для отчётов."""
    return [
        {"Параметр": "Обучение", "Значение": f"{TRAIN_START} — {TRAIN_END}"},
        {"Параметр": "Оценка", "Значение": f"{TEST_START} — {TEST_END}"},
        {"Параметр": "Сезонность m", "Значение": SEASONALITY_M},
        {"Параметр": "Шаг прогноза", "Значение": f"{FORECAST_STEP_HOURS} ч (D+1)"},
        {"Параметр": "Скользящая история", "Значение": f"{HISTORY_WINDOW_HOURS} ч"},
        {"Параметр": "Пиковый режим", "Значение": PROTOCOL["peak_mode"]},
    ]
