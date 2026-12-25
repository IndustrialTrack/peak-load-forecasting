"""Единая предобработка данных.

Модуль отвечает только за чтение сырых CSV и приведение их к одному виду.
Разбиение на train/test живёт в ``lib/split.py``, метрики — в ``lib/metrics.py``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import pandas as pd

TARGET_COL = "actual_consumption"
DATETIME_COL = "datetime"
REQUIRED_COLUMNS = ("date", "hour", "region_name", TARGET_COL)

# Короткие имена файлов для регионов из выгрузки. Всё, чего нет в словаре,
# получает slug из имени файла (см. ``region_slug``).
REGION_SLUGS = {
    "Челябинская область": "chelyabinsk_oblast",
    "Кировская область": "kirovskaya_oblast",
    "Пермский край": "permsky_krai",
    "Тюменская область": "tyumenskaya_oblast",
    "Удмуртская Республика": "udmurtskaya_respublika",
}


def region_slug(region: str, fallback: str | None = None) -> str:
    """Стабильное ASCII-имя региона для файлов результатов."""
    if region in REGION_SLUGS:
        return REGION_SLUGS[region]
    if fallback:
        return Path(fallback).stem
    return re.sub(r"\W+", "_", region.lower()).strip("_")

# Кириллица и BOM встречаются в выгрузках; порядок важен.
ENCODINGS = ("utf-8-sig", "utf-8", "cp1251")


def read_raw(path: str | Path) -> pd.DataFrame:
    """Читает сырой CSV, автоматически подбирая кодировку."""
    path = Path(path)
    last_error: UnicodeDecodeError | None = None
    for encoding in ENCODINGS:
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError as exc:  # pragma: no cover - зависит от файла
            last_error = exc
    raise UnicodeDecodeError(
        "не удалось определить кодировку файла",
        b"",
        0,
        0,
        f"{path}: {last_error}",
    )


def clean_consumption(series: pd.Series) -> pd.Series:
    """Убирает текст «МВт*ч», пробелы-разделители тысяч и приводит к float."""
    cleaned = (
        series.astype(str)
        .str.replace(r"\s*МВт\*ч", "", regex=True)
        .str.replace("\u00a0", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.strip()
        .replace({"": None, "nan": None, "None": None, "NaN": None})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Приводит сырой dataframe к единому виду с DatetimeIndex.

    Возвращает копию с индексом ``datetime`` и числовой целевой колонкой.
    Дубликаты часов удаляются (оставляется первое наблюдение).
    """
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"В данных нет обязательных колонок: {missing}")

    prepared = df.copy()
    prepared[DATETIME_COL] = pd.to_datetime(prepared["date"]) + pd.to_timedelta(
        prepared["hour"], unit="h"
    )
    prepared = prepared.sort_values(DATETIME_COL)
    prepared = prepared.drop_duplicates(subset=[DATETIME_COL], keep="first")
    prepared = prepared.set_index(DATETIME_COL)
    prepared[TARGET_COL] = clean_consumption(prepared[TARGET_COL])
    return prepared


def load_series(
    path: str | Path,
    region: str | None = None,
    *,
    fill_missing: bool = True,
) -> tuple[pd.Series, str]:
    """Загружает часовой ряд потребления и имя региона.

    Пропуски времени заполняются линейной интерполяцией, чтобы у SARIMAX
    был непрерывный часовой индекс. Если ``region`` не задан, берётся первый
    регион файла (в текущей поставке регион один).
    """
    prepared = preprocess_dataframe(read_raw(path))

    if region is not None:
        if "region_name" not in prepared.columns:
            raise ValueError("В данных нет колонки region_name")
        prepared = prepared[prepared["region_name"] == region]
        if prepared.empty:
            raise ValueError(f"Регион {region!r} не найден в {path}")

    region_name = (
        str(prepared["region_name"].iloc[0])
        if "region_name" in prepared.columns and len(prepared)
        else Path(path).stem
    )

    series = prepared[TARGET_COL].asfreq("h")
    if fill_missing and series.isna().any():
        series = series.interpolate(method="time", limit_direction="both")
    series.name = TARGET_COL
    return series, region_name


def to_clean_frame(series: pd.Series, region_name: str) -> pd.DataFrame:
    """Превращает часовой ряд в плоскую таблицу для ``data/clean``."""
    frame = series.rename(TARGET_COL).reset_index()
    frame = frame.rename(columns={frame.columns[0]: DATETIME_COL})
    frame.insert(1, "date", frame[DATETIME_COL].dt.strftime("%Y-%m-%d"))
    frame.insert(2, "hour", frame[DATETIME_COL].dt.hour)
    frame.insert(3, "region_name", region_name)
    return frame


def save_clean(
    raw_path: str | Path,
    out_path: str | Path,
    region: str | None = None,
) -> pd.DataFrame:
    """Создаёт очищенный CSV и возвращает записанный dataframe."""
    series, region_name = load_series(raw_path, region=region)
    frame = to_clean_frame(series, region_name)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False, encoding="utf-8-sig")
    return frame


def discover_regions(path: str | Path) -> list[str]:
    """Возвращает список регионов в сыром файле."""
    df = read_raw(path)
    if "region_name" not in df.columns:
        return []
    return sorted(df["region_name"].dropna().unique().tolist())


def iter_region_files(paths: Iterable[str | Path]) -> Iterable[Path]:
    """Удобный итератор по существующим CSV (для будущих регионов)."""
    for path in paths:
        path = Path(path)
        if path.is_file() and path.suffix.lower() == ".csv":
            yield path
