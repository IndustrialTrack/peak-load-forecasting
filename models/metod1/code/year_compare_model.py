"""Сравнение планового потребления и прогноза CNN на 2026 год.

Использует сохранённую модель (без переобучения), поэтому подходит для
наглядного графика «план vs CNN». Для оценки качества используйте
``LearnCNN.py`` / ``evaluate.py``.

Запуск из корня репозитория::

    python models/cnn_1d/code/year_compare_model.py
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lib.preprocessing import load_region_series  # noqa: E402
from lib.split import FORECAST_HORIZON, WINDOW_SIZE, history_before  # noqa: E402

METHOD_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "datasets" / "electricity_75.csv"
DEFAULT_MODEL_PATH = METHOD_DIR / "artifacts" / "cnn_168.keras"
DEFAULT_SCALER_PATH = METHOD_DIR / "artifacts" / "scaler.pkl"
DEFAULT_OUTPUT_DIR = METHOD_DIR / "results" / "comparison_2026"

YEAR_START = pd.Timestamp("2026-01-01 00:00:00")
YEAR_END = pd.Timestamp("2026-12-31 23:00:00")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="План vs CNN на 2026 год")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--scaler", type=Path, default=DEFAULT_SCALER_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--region", default="Челябинская область")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    actual = load_region_series(args.data, region_name=args.region)
    planned = load_region_series(
        args.data,
        region_name=args.region,
        value_column="planned_consumption",
    )
    if planned.isna().all():
        raise ValueError("В CSV нет столбца planned_consumption")

    model = tf.keras.models.load_model(args.model, compile=False)
    with open(args.scaler, "rb") as file:
        scaler = pickle.load(file)

    hours = pd.date_range(YEAR_START, YEAR_END, freq="h")
    result = pd.DataFrame(index=hours)
    result.index.name = "datetime"
    result["planned_consumption"] = planned.reindex(hours)

    predictions = []
    for day in pd.date_range(YEAR_START.normalize(), YEAR_END.normalize(), freq="D"):
        history = history_before(actual, day, window_size=WINDOW_SIZE)
        if len(history) != WINDOW_SIZE:
            continue
        scaled = scaler.transform(history.to_numpy().reshape(-1, 1)).flatten()
        prediction_scaled = model.predict(
            scaled.reshape(1, WINDOW_SIZE, 1), verbose=0
        )[0]
        prediction = scaler.inverse_transform(
            np.asarray(prediction_scaled).reshape(-1, 1)
        ).flatten()
        predictions.append(
            pd.Series(
                prediction,
                index=pd.date_range(day, periods=FORECAST_HORIZON, freq="h"),
            )
        )

    if not predictions:
        raise RuntimeError("Не удалось построить прогноз на 2026 год")

    result["cnn_prediction"] = pd.concat(predictions).reindex(hours)
    plot_data = result.dropna(subset=["planned_consumption", "cnn_prediction"])

    args.output.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output / "hourly_yearly_local_oneshot_2026.csv", encoding="utf-8-sig")

    fig, axis = plt.subplots(figsize=(16, 7))
    axis.plot(plot_data.index, plot_data["planned_consumption"], label="План")
    axis.plot(plot_data.index, plot_data["cnn_prediction"], label="Прогноз CNN")
    axis.set_title("Плановое потребление и прогноз CNN, 2026")
    axis.set_xlabel("Дата")
    axis.set_ylabel("МВт·ч")
    axis.set_xlim(YEAR_START, YEAR_END)
    axis.legend()
    axis.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(args.output / "plot_yearly_local_oneshot_2026.png", dpi=160)
    plt.close(fig)

    print(f"Сохранено: {args.output}")


if __name__ == "__main__":
    main()
