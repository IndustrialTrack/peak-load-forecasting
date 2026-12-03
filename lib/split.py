"""Границы эксперимента 2026 года и разбиение для почасового прогноза."""

import pandas as pd

TRAIN_START = pd.Timestamp("2022-01-01")
FORECAST_START = pd.Timestamp("2026-01-01")
FORECAST_STOP = pd.Timestamp("2027-01-01")
ONE_DAY = pd.Timedelta(days=1)


def split_history(data, start, stop):
    """Отделяет историю до start и прогнозируемые часы [start, stop)."""
    return data.loc[data.ds.lt(start)], data.loc[data.ds.ge(start) & data.ds.lt(stop)]
