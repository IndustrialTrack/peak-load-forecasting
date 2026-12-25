"""Проверка экономических чисел со слайда «Экономический эффект».

Числа на слайде считаются по:
- ``data/raw/electricity_75.csv`` — колонки ``planned_consumption`` и
  ``average_price`` (руб/МВт·ч);
- ``models/metod2/results/local_2026.csv`` — прогноз LightGBM ``y_pred``.

Методика:
1. Для каждых суток берутся часы с наибольшим прогнозом модели (``y_pred``)
   и часы с наибольшим планом диспетчера (``planned_consumption``) —
   отдельно для Top-1 и Top-3.
2. Для выбранных часов считается средняя цена ``average_price``.
3. Дневная выгода, %:
   (цена_модели - цена_диспетчера) / цена_диспетчера * 100.
4. Результаты усредняются по дням: за неделю 13-19.09.2026 и за период
   01.01-19.09.2026 (262 календарных дня).

Запуск из корня репозитория:
    python models/comparison/check_economic_effect.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "electricity_75.csv"
FORECAST = ROOT / "models" / "metod2" / "results" / "local_2026.csv"

PERIOD_START = "2026-01-01"
PERIOD_END = "2026-09-19"
WEEK_START = "2026-09-13"
WEEK_END = "2026-09-19"


def load_hourly() -> pd.DataFrame:
    raw = pd.read_csv(RAW, parse_dates=["date"]).drop_duplicates(["date", "hour"])
    forecast = pd.read_csv(FORECAST, parse_dates=["ds"])
    forecast["date"] = forecast["ds"].dt.normalize()
    forecast["hour"] = forecast["ds"].dt.hour

    merged = raw.merge(
        forecast[["date", "hour", "y_pred"]],
        on=["date", "hour"],
        how="inner",
    )
    merged = merged.dropna(
        subset=["average_price", "planned_consumption", "y_pred"]
    )
    return merged


def daily_benefits(hourly: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for date, day in hourly.groupby("date"):
        row: dict[str, object] = {"date": date, "hours": len(day)}
        for n in (1, 3):
            model_hours = day.nlargest(n, "y_pred")
            dispatcher_hours = day.nlargest(n, "planned_consumption")
            price_model = model_hours["average_price"].mean()
            price_dispatcher = dispatcher_hours["average_price"].mean()
            row[f"price_model_top{n}"] = price_model
            row[f"price_dispatcher_top{n}"] = price_dispatcher
            row[f"benefit_top{n}_pct"] = (
                (price_model - price_dispatcher) / price_dispatcher * 100
            )
            row[f"diff_top{n}_rub"] = price_model - price_dispatcher
        rows.append(row)
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def print_summary(daily: pd.DataFrame, label: str) -> None:
    print(f"\n{label}: {len(daily)} дней "
          f"({daily['date'].min():%Y-%m-%d} — {daily['date'].max():%Y-%m-%d})")
    for n in (1, 3):
        benefit = daily[f"benefit_top{n}_pct"]
        diff = daily[f"diff_top{n}_rub"]
        better = (diff > 0).mean() * 100
        print(
            f"  Top-{n}: средняя выгода = {benefit.mean():+.2f} %; "
            f"средняя разница цены = {diff.mean():+.1f} руб/МВт·ч; "
            f"доля дней лучше диспетчера = {better:.1f} %; "
            f"диапазон = {benefit.min():+.1f} … {benefit.max():+.1f} %"
        )
        if n == 3:
            print(
                f"         средняя цена: модель {daily[f'price_model_top{n}'].mean():.0f}, "
                f"диспетчер {daily[f'price_dispatcher_top{n}'].mean():.0f} руб/МВт·ч"
            )


def main() -> None:
    hourly = load_hourly()
    hourly = hourly[hourly["date"] >= PERIOD_START]

    week = daily_benefits(
        hourly[(hourly["date"] >= WEEK_START) & (hourly["date"] <= WEEK_END)]
    )
    period = daily_benefits(hourly[hourly["date"] <= PERIOD_END])
    year = daily_benefits(hourly)

    print_summary(week, "Неделя 13–19 сентября 2026 (LightGBM)")
    print_summary(period, "Период 01.01–19.09.2026 (262 календарных дня)")
    print_summary(year, "Весь доступный 2026 год (до 27.09.2026)")

    full_days = period[period["hours"] == 24]
    print(
        f"\nКонтроль: только полные сутки с ценами за все 24 часа "
        f"({len(full_days)} дней): "
        f"Top-3 средняя выгода = {full_days['benefit_top3_pct'].mean():+.2f} %, "
        f"доля выигрышных дней = {(full_days['diff_top3_rub'] > 0).mean() * 100:.1f} %"
    )
    full_year = year[year["hours"] == 24]
    print(
        f"Контроль по всему 2026 году, полные сутки ({len(full_year)} дней): "
        f"Top-1 = {full_year['benefit_top1_pct'].mean():+.2f} %, "
        f"Top-3 = {full_year['benefit_top3_pct'].mean():+.2f} %, "
        f"доля выигрышных дней Top-3 = {(full_year['diff_top3_rub'] > 0).mean() * 100:.1f} %"
    )


if __name__ == "__main__":
    main()
