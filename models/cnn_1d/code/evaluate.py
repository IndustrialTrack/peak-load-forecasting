"""Пересчёт единых метрик CNN по сохранённым прогнозам.

Скрипт не переобучает модель. Он читает почасовые прогнозы, считает
MAE/RMSE/MAPE/R², Top-1/3/5 и MAPE пиковых часов через ``lib/metrics.py``
и обновляет ``results/``.

Запуск из корня репозитория::

    python models/cnn_1d/code/evaluate.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lib.metrics import save_artifacts  # noqa: E402

METHOD_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = METHOD_DIR / "results"
DEFAULT_REGION = "Челябинская область"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Пересчёт метрик CNN 1D")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def resolve_predictions(path: Path | None, output_dir: Path) -> Path:
    if path is not None:
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    candidates = [
        output_dir / "predictions.csv",
        output_dir / "rolling_predictions.csv",
    ]
    candidates.extend(sorted(output_dir.glob("hourly_*_wf_*.csv")))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Не найден файл прогнозов. Укажите --input или запустите LearnCNN.py."
    )


def main() -> None:
    args = parse_args()
    path = resolve_predictions(args.input, args.output)

    frame = pd.read_csv(path, encoding="utf-8-sig")
    required = {"date", "hour", "actual_consumption", "predicted_consumption"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"В {path} нет столбцов: {sorted(missing)}")

    per_day, summary, details, monthly = save_artifacts(
        frame,
        output_dir=args.output,
        region=args.region,
        approach="local (rolling daily retrain)",
        slug="local_wf",
        make_plots=not args.no_plots,
    )

    # Таблица «регион × подход» для Задачи 2. Пока заполнен только
    # локальный вариант; пространственный результат добавляется отдельно.
    region_table = summary.copy()
    numeric = region_table.select_dtypes(include="number").columns
    region_table[numeric] = region_table[numeric].round(4)
    period = f"{details['period_start'][:7]}_{details['period_end'][:7]}"
    region_table.to_csv(
        args.output / f"summary_local_wf_{period}_by_region.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(f"Прогнозы: {path}")
    print(f"Результаты: {args.output}")
    print(summary.to_string(index=False))
    print(f"Дневных строк: {len(per_day)}; месячных: {len(monthly)}")


if __name__ == "__main__":
    main()
