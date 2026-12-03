"""Подготовить очищенные почасовые ряды из региональных выгрузок."""

from pathlib import Path

from lib.preprocessing import clean_hourly_consumption
from lib.split import FORECAST_STOP, TRAIN_START

DATA = Path(__file__).resolve().parents[1] / "data"


def main():
    clean = DATA / "clean"
    clean.mkdir(parents=True, exist_ok=True)

    for path in sorted((DATA / "raw").glob("electricity_*.csv")):
        data = clean_hourly_consumption(path, None, TRAIN_START, FORECAST_STOP)
        data.to_csv(clean / path.name, index=False)
        last_fact = data.loc[data.observed.notna(), "ds"].max()
        print(f"{path.name}: {data.observed.notna().sum()} часов с фактом, последний {last_fact}")


if __name__ == "__main__":
    main()
