"""Единая предобработка почасовых данных электропотребления.

Модуль читает исходные CSV регионов, приводит их к непрерывной часовой
сетке, аккуратно обрабатывает короткие пропуски и предоставляет
нормализацию и построение скользящих окон для моделей.

Важно: заполняются только короткие внутренние пропуски. Длинные пропуски
и пропуски на краях ряда не выдумываются, чтобы не искажать оценку.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("date", "hour", "actual_consumption")
DEFAULT_INTERPOLATE_LIMIT = 2


def parse_numeric(value) -> float:
    """Преобразует значение вида ``4 051 МВт*ч`` в число 4051.0."""
    if pd.isna(value):
        return np.nan

    text = str(value).strip()
    if not text:
        return np.nan

    text = (
        text.replace("\xa0", " ")
        .replace(",", ".")
        .replace("МВт*ч", "")
        .replace("МВт·ч", "")
        .replace("руб./МВт*ч", "")
        .replace("руб./МВт·ч", "")
        .replace(" ", "")
    )
    text = re.sub(r"[^0-9.\-]", "", text)

    if text in ("", "-", ".", "-."):
        return np.nan

    try:
        return float(text)
    except ValueError:
        return np.nan


def read_csv_any_encoding(path: str | Path) -> pd.DataFrame:
    """Читает CSV в UTF-8 (с BOM) или Windows-1251."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Файл данных не найден: {path}")

    for encoding in ("utf-8-sig", "cp1251"):
        try:
            return pd.read_csv(path, sep=None, engine="python", encoding=encoding)
        except UnicodeDecodeError:
            continue

    raise UnicodeDecodeError("unknown", b"", 0, 1, f"Не удалось прочитать {path}")


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Убирает BOM, пробелы и приводит названия столбцов к нижнему регистру."""
    frame = frame.copy()
    frame.columns = [
        str(column).replace("\ufeff", "").strip().lower()
        for column in frame.columns
    ]
    return frame


def to_hourly_series(
    frame: pd.DataFrame,
    *,
    region_name: str | None = None,
    value_column: str = "actual_consumption",
    interpolate_limit: int = DEFAULT_INTERPOLATE_LIMIT,
) -> pd.Series:
    """Строит непрерывный часовой ряд из таблицы с колонками date/hour.

    Parameters
    ----------
    frame:
        Таблица с колонками ``date``, ``hour`` и значением потребления.
    region_name:
        Если задан и в таблице есть ``region_name``, берётся только этот регион.
    value_column:
        Название столбца со значением нагрузки.
    interpolate_limit:
        Максимальная длина внутреннего пропуска (в часах), который
        разрешено заполнить интерполяцией.
    """
    frame = normalize_columns(frame)

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if value_column not in frame.columns and value_column not in missing:
        missing.append(value_column)
    if missing:
        raise ValueError(f"В файле отсутствуют обязательные столбцы: {missing}")

    if region_name is not None and "region_name" in frame.columns:
        available = frame["region_name"].dropna().astype(str).unique()
        matched = [name for name in available if name.strip() == str(region_name).strip()]
        if not matched:
            raise ValueError(
                f"Регион {region_name!r} не найден. Доступные регионы: {sorted(available)}"
            )
        frame = frame[frame["region_name"].astype(str).str.strip() == matched[0]]

    hour = pd.to_numeric(
        frame["hour"].astype(str).str.extract(r"(\d+)", expand=False),
        errors="coerce",
    )
    timestamp = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    timestamp = timestamp + pd.to_timedelta(hour, unit="h")

    values = frame[value_column].map(parse_numeric)

    series = pd.Series(values.to_numpy(), index=timestamp, name=value_column)
    series = series[~series.index.isna()]
    series = series.sort_index()
    series = series[~series.index.duplicated(keep="last")]

    full_index = pd.date_range(series.index.min(), series.index.max(), freq="h")
    series = series.reindex(full_index)
    series.index.name = "timestamp"

    if interpolate_limit and series.isna().any():
        # Только внутренние короткие пропуски: длинные дырки и края остаются NaN.
        series = series.interpolate(
            method="time",
            limit=interpolate_limit,
            limit_area="inside",
        )

    return series.astype(float)


def load_region_series(
    path: str | Path,
    *,
    region_name: str | None = None,
    value_column: str = "actual_consumption",
    interpolate_limit: int = DEFAULT_INTERPOLATE_LIMIT,
) -> pd.Series:
    """Читает CSV региона и возвращает непрерывный часовой ряд."""
    return to_hourly_series(
        read_csv_any_encoding(path),
        region_name=region_name,
        value_column=value_column,
        interpolate_limit=interpolate_limit,
    )


def load_multi_region_frame(
    paths: Sequence[str | Path],
    *,
    names: Sequence[str] | None = None,
    value_column: str = "actual_consumption",
    interpolate_limit: int = DEFAULT_INTERPOLATE_LIMIT,
) -> pd.DataFrame:
    """Читает несколько регионов и выравнивает их по общей часовой сетке."""
    if names is None:
        names = [Path(path).stem for path in paths]
    if len(names) != len(paths):
        raise ValueError("Количество имён регионов не совпадает с количеством файлов")

    series = [
        load_region_series(
            path,
            value_column=value_column,
            interpolate_limit=interpolate_limit,
        ).rename(name)
        for name, path in zip(names, paths)
    ]

    start = max(item.index.min() for item in series)
    end = min(item.index.max() for item in series)
    index = pd.date_range(start, end, freq="h")

    frame = pd.concat([item.reindex(index) for item in series], axis=1)
    frame.index.name = "timestamp"
    return frame


class StandardScaler:
    """Простой StandardScaler без утечки: fit только на обучающей истории."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, values) -> "StandardScaler":
        array = np.asarray(values, dtype=np.float64)
        if array.ndim == 1:
            array = array.reshape(-1, 1)

        mean = np.nanmean(array, axis=0)
        std = np.nanstd(array, axis=0)

        mean = np.where(np.isfinite(mean), mean, 0.0)
        std = np.where(np.isfinite(std) & (std > 0), std, 1.0)

        self.mean_ = mean
        self.std_ = std
        return self

    def transform(self, values) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Scaler не обучен: сначала вызовите fit().")
        array = np.asarray(values, dtype=np.float64)
        return (array - self.mean_) / self.std_

    def inverse_transform(self, values) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Scaler не обучен: сначала вызовите fit().")
        array = np.asarray(values, dtype=np.float64)
        return array * self.std_ + self.mean_

    def fit_transform(self, values) -> np.ndarray:
        return self.fit(values).transform(values)


def make_windows(
    values,
    window_size: int = 168,
    forecast_horizon: int = 24,
    *,
    target_column: int | None = None,
):
    """Создаёт окна ``(X, y)`` для почасового прогноза.

    ``X`` имеет форму ``(samples, window_size, features)``, ``y`` —
    ``(samples, forecast_horizon)``. Окна с NaN отбрасываются.

    Если ``target_column`` задан, прогнозируется только этот столбец
    (полезно для пространственной модели: вход — все регионы, выход —
    целевой регион).
    """
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 1:
        values = values.reshape(-1, 1)

    total_length = window_size + forecast_horizon
    if len(values) < total_length:
        return (
            np.empty((0, window_size, values.shape[1]), dtype=np.float32),
            np.empty((0, forecast_horizon), dtype=np.float32),
        )

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []

    for start in range(len(values) - total_length + 1):
        window = values[start:start + window_size]
        if target_column is None:
            target = values[start + window_size:start + total_length]
            # Для одномерного ряда возвращаем плоский y (samples, horizon),
            # а не (samples, horizon, 1).
            if target.ndim > 1 and target.shape[-1] == 1:
                target = target[:, 0]
        else:
            target = values[
                start + window_size:start + total_length,
                target_column,
            ]

        if not np.isfinite(window).all() or not np.isfinite(target).all():
            continue

        xs.append(window)
        ys.append(target)

    if not xs:
        return (
            np.empty((0, window_size, values.shape[1]), dtype=np.float32),
            np.empty((0, forecast_horizon), dtype=np.float32),
        )

    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def as_float_series(values: Iterable[float]) -> pd.Series:
    """Удобный помощник для единообразного приведения ряда к float."""
    return pd.Series(values, dtype="float64")
