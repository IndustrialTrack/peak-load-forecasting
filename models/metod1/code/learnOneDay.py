"""Прогноз CNN на один выбранный день по сохранённой модели.

Запуск из корня репозитория::

    python models/cnn_1d/code/learnOneDay.py --date 2026-09-26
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

from lib.metrics import evaluate_day  # noqa: E402
from lib.preprocessing import load_region_series  # noqa: E402
from lib.split import FORECAST_HORIZON, WINDOW_SIZE, actual_day, history_before  # noqa: E402

METHOD_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "datasets" / "electricity_75.csv"
DEFAULT_MODEL_PATH = METHOD_DIR / "artifacts" / "cnn_168.keras"
DEFAULT_SCALER_PATH = METHOD_DIR / "artifacts" / "scaler.pkl"
DEFAULT_OUTPUT_DIR = METHOD_DIR / "results" / "one_day"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CNN 1D: прогноз на один день")
    parser.add_argument("--date", required=True, help="Дата в формате YYYY-MM-DD")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--scaler", type=Path, default=DEFAULT_SCALER_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--region", default="Челябинская область")
    return parser.parse_args()


def load_saved_model(model_path: Path, scaler_path: Path):
    if not model_path.is_file():
        raise FileNotFoundError(f"Не найдена модель: {model_path}")
    if not scaler_path.is_file():
        raise FileNotFoundError(f"Не найден scaler: {scaler_path}")
    model = tf.keras.models.load_model(model_path)
    with open(scaler_path, "rb") as file:
        scaler = pickle.load(file)
    return model, scaler


def predict_day(model, scaler, series: pd.Series, target_date: str) -> pd.DataFrame:
    day = pd.Timestamp(target_date).normalize()
    history = history_before(series, day, window_size=WINDOW_SIZE)
    if len(history) != WINDOW_SIZE:
        raise ValueError(f"Нужно {WINDOW_SIZE} часов истории, найдено {len(history)}")

    scaled = scaler.transform(history.to_numpy().reshape(-1, 1)).flatten()
    prediction_scaled = model.predict(
        scaled.reshape(1, WINDOW_SIZE, 1), verbose=0
    )[0]
    prediction = scaler.inverse_transform(
        np.asarray(prediction_scaled).reshape(-1, 1)
    ).flatten()

    return pd.DataFrame(
        {
            "datetime": pd.date_range(day, periods=FORECAST_HORIZON, freq="h"),
            "predicted_consumption": prediction,
        }
    )


def save_metrics_and_plot(
    forecast: pd.DataFrame,
    series: pd.Series,
    day: pd.Timestamp,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    actual = actual_day(series, day, horizon=FORECAST_HORIZON)
    predicted = forecast.set_index("datetime")["predicted_consumption"].reindex(
        actual.index
    )

    metrics = evaluate_day(actual.to_numpy(), predicted.to_numpy())
    lines = [
        "CNN 1D — МЕТРИКИ ЗА ДЕНЬ",
        f"Дата: {day:%Y-%m-%d}",
        f"Фактических часов: {int(actual.notna().sum())}/24",
        "",
        f"MAE:  {metrics['MAE']:.4f} МВт·ч",
        f"RMSE: {metrics['RMSE']:.4f} МВт·ч",
        f"MAPE: {metrics['MAPE']:.4f} %",
        f"R²:   {metrics['R2']:.4f}",
        f"Top-1 hit: {metrics['Top1_hit']:.2f} %",
        f"Top-3 hit: {metrics['Top3_hit']:.2f} %",
        f"Top-5 hit: {metrics['Top5_hit']:.2f} %",
        f"MAPE пиковых часов: {metrics['Peak_MAPE']:.4f} %",
    ]
    (output_dir / f"summary_day_local_oneshot_{day:%Y-%m-%d}.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    axes[0].plot(actual.index.hour, actual.to_numpy(), marker="o")
    axes[0].set_title(f"Фактическое потребление: {day:%Y-%m-%d}")
    axes[0].set_ylabel("МВт·ч")
    axes[0].set_xticks(range(24))
    axes[0].grid(True)

    axes[1].plot(
        forecast["datetime"].dt.hour,
        forecast["predicted_consumption"].to_numpy(),
        marker="o",
    )
    axes[1].set_title(f"Прогноз CNN 1D: {day:%Y-%m-%d}")
    axes[1].set_xlabel("Час")
    axes[1].set_ylabel("МВт·ч")
    axes[1].set_xticks(range(24))
    axes[1].grid(True)

    values = np.concatenate(
        (actual.to_numpy(dtype=float), forecast["predicted_consumption"].to_numpy())
    )
    values = values[np.isfinite(values)]
    if len(values):
        low, high = values.min(), values.max()
        padding = (high - low) * 0.05 or max(abs(low) * 0.05, 1)
        for axis in axes:
            axis.set_ylim(low - padding, high + padding)

    fig.tight_layout()
    fig.savefig(output_dir / f"plot_day_local_oneshot_{day:%Y-%m-%d}.png", dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    day = pd.Timestamp(args.date).normalize()

    series = load_region_series(args.data, region_name=args.region)
    model, scaler = load_saved_model(args.model, args.scaler)
    forecast = predict_day(model, scaler, series, args.date)

    print(forecast.to_string(index=False))
    save_metrics_and_plot(forecast, series, day, args.output)
    print(f"Результаты: {args.output}")


if __name__ == "__main__":
    main()
