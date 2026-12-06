"""Локальная версия пользовательского пайплайна Prophet."""
from pathlib import Path
import numpy as np
import pandas as pd
from prophet import Prophet

from lib.preprocessing import load_region_series, parse_numeric, read_csv_any_encoding
from lib.split import TRAIN_START, FORECAST_HORIZON, history_before

def russian_holidays(years) -> pd.DataFrame:
    """
    Нерабочие праздничные дни РФ. Фиксированные даты одинаковы из года
    в год; новогодние "длинные выходные" (2-8 января) фактически каждый
    год сдвигаются постановлением правительства на день-два, но ядро
    (1,2,3,7 января) неизменно — для прогноза потребления этого достаточно,
    точный перенос выходных значим только для ±1 дня около праздника.
    """
    fixed_md = ["01-01", "01-02", "01-03", "01-07",  # новогодние каникулы (ядро)
                "02-23", "03-08", "05-01", "05-09", "06-12", "11-04"]
    dates = [f"{y}-{md}" for y in years for md in fixed_md]
    return pd.DataFrame({"holiday": "ru_holiday", "ds": pd.to_datetime(dates)})



GRID = (0.01, 0.05, 0.1)
BASE_CPS = 0.05


def load_panel(data_dir):
    root = Path(data_dir)
    clean = {p.stem: p for p in (root / "clean").glob("electricity_*.csv")}
    raw = {p.stem: p for p in (root / "raw").glob("electricity_*.csv")}
    if not clean or clean.keys() != raw.keys():
        raise ValueError(f"Проверьте пары data/raw и data/clean в {root}")
    loads, prices = {}, {}
    for stem, path in sorted(clean.items()):
        region = stem.split("_")[-1]
        y = load_region_series(path, value_column="observed", interpolate_limit=0).loc[TRAIN_START:]
        frame = read_csv_any_encoding(raw[stem])
        ts = pd.to_datetime(frame.date) + pd.to_timedelta(frame.hour.astype(int), unit="h")
        # Strip unit suffix first: its punctuation can occur in the raw price.
        numeric = frame.average_price.astype(str).str.extract(r"^\s*([\d\s.,+-]+)", expand=False)
        price = pd.Series(numeric.map(parse_numeric).to_numpy(), index=ts)
        loads[region] = y
        prices[region] = price.groupby(level=0).last().reindex(y.index)
    return loads, prices


def predict_day(y, price, day, cps, window_years=4):
    start = max(y.index.min(), day - pd.DateOffset(years=window_years))
    if window_years < 1:
        raise ValueError(f"Длина окна в годах должна быть положительной")
    history = history_before(y.loc[start:], day)
    idx = pd.date_range(day, periods=FORECAST_HORIZON, freq="h")
    # Forecast-hour prices come exclusively from dates before the forecast origin.
    lag = price.loc[price.index < day].ffill().shift(freq="24h")
    train = pd.DataFrame({"ds": history.index, "y": history.values,
                          "price": lag.reindex(history.index).values}).dropna()
    future = pd.DataFrame({"ds": idx, "price": lag.reindex(idx).values})
    if train.empty or future.price.isna().any():
        raise ValueError(f"Недостаточно истории цены для {day}")
    hol = russian_holidays(range(train.ds.dt.year.min(), day.year + 2))
    model = Prophet(growth="linear", daily_seasonality=True, weekly_seasonality=True,
                    yearly_seasonality=True, holidays=hol, interval_width=0.8,
                    changepoint_prior_scale=cps)
    model.add_regressor("price")
    seed = int(day.strftime("%Y%m%d"))
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        model.fit(train, seed=seed)
        return model.predict(future)[["ds", "yhat", "yhat_lower", "yhat_upper"]]
    finally:
        np.random.set_state(state)


