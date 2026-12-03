"""Контрольный эксперимент local vs spatial для CNN 1D (Задача 2).

Оба варианта обучаются ОДИН раз на истории до 2026-01-01 и далее не
переобучаются. Это отдельный контролируемый эксперимент: он нужен только
для ответа на вопрос, помогает ли учёт соседних регионов. Основной
результат Задачи 1 — ежедневное переобучение в ``LearnCNN.py``.

Запуск из корня репозитория::

    python models/cnn_1d/code/compare_local_vs_spatial.py --epochs 20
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

from lib.metrics import save_artifacts  # noqa: E402
from lib.preprocessing import StandardScaler, load_multi_region_frame, make_windows  # noqa: E402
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
DATA_DIR = PROJECT_ROOT / "datasets"
OUTPUT_DIR = METHOD_DIR / "results" / "spatial_experiment"

REGION_FILES = [
    "electricity_33.csv",
    "electricity_57.csv",
    "electricity_71.csv",
    "electricity_75.csv",
    "electricity_94.csv",
]
TARGET_FILE = "electricity_75.csv"
DEFAULT_EPOCHS = 20
DEFAULT_BATCH_SIZE = 32
DEFAULT_SEED = 42


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def build_model(window_size: int, horizon: int, features: int) -> tf.keras.Model:
    model = Sequential(
        [
            Input(shape=(window_size, features)),
            Conv1D(64, kernel_size=3, activation="relu", padding="same"),
            MaxPooling1D(pool_size=2),
            Conv1D(32, kernel_size=3, activation="relu", padding="same"),
            Flatten(),
            Dense(128, activation="relu"),
            Dropout(0.2),
            Dense(horizon),
        ]
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="mse")
    return model


def train_once(
    values: np.ndarray,
    *,
    target_column: int | None,
    epochs: int,
    batch_size: int,
) -> tuple[tf.keras.Model, StandardScaler]:
    scaler = StandardScaler().fit(values)
    scaled = scaler.transform(values)
    x_train, y_train = make_windows(
        scaled, WINDOW_SIZE, FORECAST_HORIZON, target_column=target_column
    )
    if len(x_train) < 10:
        raise ValueError("Недостаточно обучающих окон")

    features = 1 if target_column is not None and values.ndim == 1 else values.shape[1]
    model = build_model(WINDOW_SIZE, FORECAST_HORIZON, features)
    model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        shuffle=False,
        verbose=0,
        callbacks=[
            EarlyStopping(
                monitor="val_loss", patience=8, restore_best_weights=True
            ),
            ReduceLROnPlateau(
                monitor="val_loss", patience=4, factor=0.5, min_lr=1e-5
            ),
        ],
    )
    return model, scaler


def forecast_fixed(
    model: tf.keras.Model,
    scaler: StandardScaler,
    history: np.ndarray,
    target_column: int | None,
) -> np.ndarray:
    window = history[-WINDOW_SIZE:]
    scaled = scaler.transform(window)
    if target_column is None:
        model_input = scaled.reshape(1, WINDOW_SIZE, 1)
    else:
        model_input = scaled.reshape(1, WINDOW_SIZE, -1)
    prediction_scaled = model.predict(model_input, verbose=0)[0]
    if target_column is None:
        return np.asarray(scaler.inverse_transform(prediction_scaled), dtype=float)
    return np.asarray(
        prediction_scaled * scaler.std_[target_column] + scaler.mean_[target_column],
        dtype=float,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="local vs spatial CNN (one-shot)")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-days", type=int, default=0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    paths = [DATA_DIR / name for name in REGION_FILES]
    names = [Path(name).stem for name in REGION_FILES]
    frame = load_multi_region_frame(paths, names=names)
    target = Path(TARGET_FILE).stem
    target_idx = names.index(target)

    train_end = pd.Timestamp(TEST_START) - pd.Timedelta(hours=1)
    train_frame = frame.loc[:train_end].dropna()
    if train_frame.empty:
        raise RuntimeError("Пустая обучающая выборка")

    print(f"Обучение до {train_end}; окон: {len(train_frame)}")

    local_values = train_frame[target].to_numpy().reshape(-1, 1)
    local_model, local_scaler = train_once(
        local_values,
        target_column=None,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )

    spatial_values = train_frame.to_numpy()
    spatial_model, spatial_scaler = train_once(
        spatial_values,
        target_column=target_idx,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )

    dates = evaluation_dates(
        frame[target], test_start=TEST_START, test_end=TEST_END
    )
    if args.max_days and args.max_days > 0:
        dates = dates[: args.max_days]

    local_rows: list[dict] = []
    spatial_rows: list[dict] = []

    for number, day in enumerate(dates, start=1):
        actual = actual_day(frame[target], day)
        if len(actual) != FORECAST_HORIZON or actual.isna().any():
            continue

        history = frame.loc[: day - pd.Timedelta(hours=1)].dropna()
        if len(history) < WINDOW_SIZE:
            continue

        local_prediction = forecast_fixed(
            local_model,
            local_scaler,
            history[target].to_numpy().reshape(-1, 1),
            target_column=None,
        )
        spatial_prediction = forecast_fixed(
            spatial_model,
            spatial_scaler,
            history[names].to_numpy(),
            target_column=target_idx,
        )

        for hour in range(FORECAST_HORIZON):
            common = {
                "date": day.strftime("%Y-%m-%d"),
                "hour": hour,
                "actual_consumption": float(actual.iloc[hour]),
            }
            local_rows.append(
                {**common, "predicted_consumption": float(local_prediction[hour])}
            )
            spatial_rows.append(
                {**common, "predicted_consumption": float(spatial_prediction[hour])}
            )

        if number % 25 == 0:
            print(f"[{number}/{len(dates)}] {day.date()}")

    if not local_rows:
        raise RuntimeError("Не удалось получить прогнозы")

    local_frame = pd.DataFrame(local_rows)
    spatial_frame = pd.DataFrame(spatial_rows)

    local_per_day, local_summary, _, _ = save_artifacts(
        local_frame,
        output_dir=args.output / "local",
        region="Челябинская область",
        approach="local (one-shot)",
    )
    spatial_per_day, spatial_summary, _, _ = save_artifacts(
        spatial_frame,
        output_dir=args.output / "spatial",
        region="Челябинская область",
        approach="spatial (one-shot, all regions as inputs)",
    )

    comparison = pd.concat([local_summary, spatial_summary], ignore_index=True)
    numeric = comparison.select_dtypes(include="number").columns
    comparison[numeric] = comparison[numeric].round(4)
    comparison.to_csv(
        args.output / "metrics_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(comparison.to_string(index=False))
    print(f"Результаты: {args.output}")


if __name__ == "__main__":
    main()
