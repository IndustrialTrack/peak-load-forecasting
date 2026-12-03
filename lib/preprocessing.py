"""Очистка почасовых фактов и календарные признаки."""

import holidays
import numpy as np
import pandas as pd

PRE_HOLIDAYS = ["2022-02-22", "2022-03-05", "2022-04-30", "2022-05-07", "2022-06-11", "2022-11-03",
                "2023-02-22", "2023-03-07", "2023-04-28", "2023-05-05", "2023-06-09", "2023-11-03",
                "2024-02-22", "2024-03-07", "2024-04-27", "2024-05-08", "2024-06-11", "2024-11-02",
                "2025-01-08", "2025-02-22", "2025-03-07", "2025-04-30", "2025-05-08", "2025-06-11", "2025-11-03"]

def numeric(s):
    return pd.to_numeric(s.astype(str).str.replace("МВт*ч", "", regex=False)
                         .str.replace(r"\s+", "", regex=True)
                         .str.replace(",", ".", regex=False), errors="coerce")

def add_calendar(frame, years):
    frame = frame.copy()
    cal = holidays.Russia(years=years)
    hd = np.array(sorted(cal.keys()), dtype="datetime64[D]")
    days = frame.ds.to_numpy().astype("datetime64[D]")
    left = np.searchsorted(hd, days, side="left")
    right = np.searchsorted(hd, days, side="right") - 1
    frame["is_weekend"] = frame.ds.dt.dayofweek.ge(5).astype(int)
    frame["is_holiday"] = np.isin(days, hd).astype(int)
    frame["is_day_off"] = (frame.is_weekend.eq(1) | frame.is_holiday.eq(1)).astype(int)
    frame["is_pre_holiday"] = np.isin(days, np.array(PRE_HOLIDAYS, dtype="datetime64[D]")).astype(int)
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
