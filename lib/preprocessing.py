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


def _clean_series_from_frame(
    frame: pd.DataFrame,
    *,
    path: str | Path,
    value_column: str = "actual_consumption",
    interpolate_limit: int = DEFAULT_INTERPOLATE_LIMIT,
) -> pd.Series:
    """Строит ряд из уже очищенного файла с колонками ``ds`` и ``y``."""
    frame = normalize_columns(frame)
    if value_column not in frame.columns:
        # В data/clean observed — фактический ряд, y — уже заполненный.
        # Для обучения и оценки берём observed, чтобы не оценивать ffill.
        for candidate in ("observed", "actual_consumption", "y"):
            if candidate in frame.columns:
                value_column = candidate
                break
    if "ds" not in frame.columns or value_column not in frame.columns:
        raise ValueError(
            f"В {path} нет колонок ds/{value_column}; "
            f"доступны: {list(frame.columns)}"
        )

    values = pd.to_numeric(frame[value_column], errors="coerce")
    timestamps = pd.to_datetime(frame["ds"], errors="coerce")
    series = pd.Series(values.to_numpy(), index=timestamps, name=Path(path).stem)
    series = series[~series.index.isna()].sort_index()
    series = series[~series.index.duplicated(keep="last")]

    full_index = pd.date_range(series.index.min(), series.index.max(), freq="h")
    series = series.reindex(full_index)
    series.index.name = "timestamp"

    if interpolate_limit and series.isna().any():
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
    """Читает CSV региона (raw или clean) и возвращает часовой ряд."""
    frame = read_csv_any_encoding(path)
    if "ds" in normalize_columns(frame).columns:
        if region_name is not None and "region_name" in normalize_columns(frame).columns:
            frame = normalize_columns(frame)
            frame = frame[frame["region_name"].astype(str).str.strip() == str(region_name).strip()]
        return _clean_series_from_frame(
            frame,
            path=path,
            value_column=value_column,
            interpolate_limit=interpolate_limit,
        )
    return to_hourly_series(
        frame,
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


def numeric(s):
    return pd.to_numeric(s.astype(str).str.replace("МВт*ч", "", regex=False)
                         .str.replace(r"\s+", "", regex=True)
                         .str.replace(",", ".", regex=False), errors="coerce")

def add_calendar(frame, years):
    import holidays
    frame = frame.copy()
    cal = holidays.Russia(years=years)
    hd = np.array(sorted(cal.keys()), dtype="datetime64[D]")
    days = frame.ds.to_numpy().astype("datetime64[D]")
    left = np.searchsorted(hd, days, side="left")
    right = np.searchsorted(hd, days, side="right") - 1
    frame["is_weekend"] = frame.ds.dt.dayofweek.ge(5).astype(int)
    frame["is_holiday"] = np.isin(days, hd).astype(int)
    frame["is_day_off"] = (frame.is_weekend.eq(1) | frame.is_holiday.eq(1)).astype(int)
    # День перед праздником: на день раньше каждой даты из календаря.
    pre_holidays = hd - np.timedelta64(1, "D")
    frame["is_pre_holiday"] = np.isin(days, pre_holidays).astype(int)
    frame["is_post_holiday"] = np.isin(days, hd + np.timedelta64(1, "D")).astype(int)
    frame["days_to_holiday"] = np.where(left < len(hd), (hd[np.minimum(left, len(hd) - 1)] - days).astype(int), 365)
    frame["days_from_holiday"] = np.where(right >= 0, (days - hd[np.maximum(right, 0)]).astype(int), 365)
    frame["is_new_year_period"] = ((frame.ds.dt.month.eq(1) & frame.ds.dt.day.le(8)) |
                                     (frame.ds.dt.month.eq(12) & frame.ds.dt.day.eq(31))).astype(int)
    frame["is_may_holidays"] = (frame.ds.dt.month.eq(5) & frame.ds.dt.day.le(10)).astype(int)
    return frame

def clean_hourly_consumption(path, region, start, stop):
    """Сохраняет исходный факт отдельно от ряда с прямым заполнением."""
    try:
        raw = pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        raw = pd.read_csv(path, encoding="cp1251")

    if region is None:
        regions = raw.region_name.dropna().unique()
        if len(regions) != 1:
            raise ValueError(f"В {path} должен быть один регион для автоматической обработки")
        region = regions[0]

    raw = raw.loc[raw.region_name.eq(region), ["date", "hour", "actual_consumption"]].copy()
    if raw.empty:
        raise ValueError(f"В {path} нет данных для региона «{region}»")

    raw["ds"] = pd.to_datetime(raw.date) + pd.to_timedelta(raw.hour, unit="h")
    raw["observed"] = numeric(raw.actual_consumption)
    raw["observed"] = raw.observed.where(raw.observed.gt(0))
    observed_by_hour = raw.groupby("ds")["observed"]
    if observed_by_hour.nunique().gt(1).any():
        raise ValueError(f"В {path} есть разные факты за один и тот же час")

    hours = pd.date_range(start, stop, freq="h", inclusive="left", name="ds")
    data = observed_by_hour.first().reindex(hours).reset_index()
    data["y"] = data.observed.ffill()
    return data
