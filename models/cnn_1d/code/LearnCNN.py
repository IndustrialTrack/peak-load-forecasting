"""Walk-forward прогноз 1D CNN на сутки вперёд.

Единый протокол (Задача 1):
* вход — последние 168 часов фактического потребления;
* выход — 24 часа прогнозируемого дня;
* обучение — вся история строго до 00:00 прогнозируемого дня;
* тест — 2026 год (фактически доступный период);
* переобучение — каждый день (расширяющееся окно).

Модуль использует общие ``lib.preprocessing``, ``lib.split`` и ``lib.metrics``.
Запуск из корня репозитория::

    python models/cnn_1d/code/LearnCNN.py

Быстрая проверка на нескольких днях::

    python models/cnn_1d/code/LearnCNN.py --max-days 3 --epochs 2
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import Conv1D, Dense, Dropout, Flatten, Input, MaxPooling1D

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lib.metrics import evaluate_day, save_artifacts  # noqa: E402
from lib.preprocessing import StandardScaler, load_region_series, make_windows  # noqa: E402
from lib.split import (  # noqa: E402
    FORECAST_HORIZON,
    TEST_END,
    TEST_START,
    WINDOW_SIZE,
    actual_day,
    evaluation_dates,
    history_before,
)

METHOD_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "datasets" / "electricity_75.csv"
DEFAULT_RESULTS_DIR = METHOD_DIR / "results"

# Параметры модели (зафиксированы и описаны в README метода).
DEFAULT_EPOCHS = 50
DEFAULT_BATCH_SIZE = 32
DEFAULT_VALIDATION_SPLIT = 0.1
DEFAULT_EARLY_STOPPING_PATIENCE = 8
DEFAULT_REDUCE_LR_PATIENCE = 4
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_SEED = 42
DEFAULT_REGION = "Челябинская область"


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def build_model(window_size: int, horizon: int) -> tf.keras.Model:
    """Архитектура: Conv1D(64) → MaxPool → Conv1D(32) → Dense(128) → Dense(24)."""
    model = Sequential(
        [
            Input(shape=(window_size, 1)),
            Conv1D(64, kernel_size=3, activation="relu", padding="same"),
            MaxPooling1D(pool_size=2),
            Conv1D(32, kernel_size=3, activation="relu", padding="same"),
            Flatten(),
            Dense(128, activation="relu"),
            Dropout(0.2),
            Dense(horizon),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=DEFAULT_LEARNING_RATE),
        loss="mse",
    )
    return model


def train_model(
    history_values,
    *,
    window_size: int = WINDOW_SIZE,
    horizon: int = FORECAST_HORIZON,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[tf.keras.Model, StandardScaler]:
    """Обучает CNN на всей доступной истории до прогнозируемого дня."""
    values = np.asarray(history_values, dtype=np.float64)

    if np.isfinite(values).sum() == 0:
        raise ValueError("Нет валидных исторических значений для обучения")

    scaler = StandardScaler().fit(values)
    scaled = scaler.transform(values)

    x_train, y_train = make_windows(scaled, window_size, horizon)
    if len(x_train) < 10:
        raise ValueError("Недостаточно обучающих окон")

    model = build_model(window_size, horizon)
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=DEFAULT_EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=0,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=DEFAULT_REDUCE_LR_PATIENCE,
            min_lr=1e-5,
            verbose=0,
        ),
    ]

    model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=DEFAULT_VALIDATION_SPLIT,
        shuffle=False,
        callbacks=callbacks,
        verbose=0,
    )
    return model, scaler


def predict_day(
    model: tf.keras.Model,
    scaler: StandardScaler,
    history_values,
    *,
    window_size: int = WINDOW_SIZE,
    horizon: int = FORECAST_HORIZON,
) -> np.ndarray:
    """Прогноз следующих 24 часов по последним 168 часам."""
    values = np.asarray(history_values, dtype=np.float64)
    if len(values) < window_size:
        raise ValueError("Недостаточно истории для прогноза")

    window = values[-window_size:]
    if not np.isfinite(window).all():
        raise ValueError("Последние 168 часов содержат пропуски")

    scaled = scaler.transform(window)
    model_input = np.asarray(scaled, dtype=np.float32).reshape(1, window_size, 1)
    prediction_scaled = model.predict(model_input, verbose=0)[0]
    return np.asarray(scaler.inverse_transform(prediction_scaled), dtype=np.float64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Walk-forward CNN 1D на 2026 год")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--start", default=str(TEST_START.date()))
    parser.add_argument("--end", default=str(TEST_END.date()))
    parser.add_argument("--max-days", type=int, default=0, help="0 — все доступные дни")
    parser.add_argument("--window", type=int, default=WINDOW_SIZE)
    parser.add_argument("--horizon", type=int, default=FORECAST_HORIZON)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    series = load_region_series(args.data, region_name=args.region)
    print(f"Данные: {series.index.min()} — {series.index.max()}, часов: {len(series)}")

    dates = evaluation_dates(
        series,
        test_start=args.start,
        test_end=args.end,
        horizon=args.horizon,
    )
    if args.max_days and args.max_days > 0:
        dates = dates[: args.max_days]

    if not dates:
        raise RuntimeError("Нет полных суток для оценки в выбранном периоде")

    print(f"Дней для прогноза: {len(dates)}")

    predictions: list[dict] = []
    for number, day in enumerate(dates, start=1):
        history = history_before(series, day)
        actual = actual_day(series, day, horizon=args.horizon)

        if len(history) < args.window or len(actual) != args.horizon:
            print(f"[{number}/{len(dates)}] {day.date()} — пропуск: мало данных")
            continue
        if history.iloc[-args.window:].isna().any() or actual.isna().any():
            print(f"[{number}/{len(dates)}] {day.date()} — пропуск: есть пропуски")
            continue

        model, scaler = train_model(
            history.to_numpy(),
            window_size=args.window,
            horizon=args.horizon,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        forecast = predict_day(
            model,
            scaler,
            history.to_numpy(),
            window_size=args.window,
            horizon=args.horizon,
        )

        daily = evaluate_day(actual.to_numpy(), forecast)
        print(
            f"[{number}/{len(dates)}] {day.date()} "
            f"MAE={daily['MAE']:.2f} MAPE={daily['MAPE']:.2f}% "
            f"Top-3={daily['Top3_hit']:.1f}%"
        )

        for hour in range(args.horizon):
            predictions.append(
                {
                    "date": day.strftime("%Y-%m-%d"),
                    "hour": hour,
                    "actual_consumption": float(actual.iloc[hour]),
                    "predicted_consumption": float(forecast[hour]),
                }
            )

        del model
        tf.keras.backend.clear_session()

    if not predictions:
        raise RuntimeError("Не удалось получить ни одного прогноза")

    frame = pd.DataFrame(predictions)
    save_artifacts(
        frame,
        output_dir=args.output,
        region=args.region or "",
        approach="local (rolling daily retrain)",
        slug="local_wf",
        make_plots=not args.no_plots,
    )
    print(f"Результаты сохранены: {args.output}")


if __name__ == "__main__":
    main()
