"""Пространственный вариант CNN 1D (Задача 2).

Вход модели — последние 168 часов по нескольким регионам, выход — 24 часа
целевого региона (по умолчанию Челябинская область). Это позволяет
проверить, помогает ли учёт соседних энергосистем локальному прогнозу.

Запуск из корня репозитория::

    python models/cnn_1d/code/LearnCNN_MultiRegion.py

Полный walk-forward на 2026 год требует ежедневного переобучения и
занимает много времени. Для проверки кода используйте ``--max-days``.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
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
    TRAIN_START,
    WINDOW_SIZE,
    actual_day,
    evaluation_dates,
    history_before,
)

METHOD_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "datasets"
OUTPUT_DIR = METHOD_DIR / "results" / "multi_region_2026"

DEFAULT_REGION_FILES = [
    "electricity_33.csv",
    "electricity_57.csv",
    "electricity_71.csv",
    "electricity_75.csv",
    "electricity_94.csv",
]
DEFAULT_TARGET_FILE = "electricity_75.csv"
DEFAULT_EPOCHS = 50
DEFAULT_BATCH_SIZE = 32
DEFAULT_SEED = 42
DEFAULT_WORKERS = min(2, os.cpu_count() or 1)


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


def forecast_one_day(payload: dict) -> list[dict]:
    """Обучает пространственную CNN по истории до дня и строит прогноз."""
    day = pd.Timestamp(payload["day"])
    frame = pd.DataFrame(
        payload["values"],
        index=pd.DatetimeIndex(payload["index"]),
        columns=payload["columns"],
    )
    target = payload["target"]
    window = payload["window"]
    horizon = payload["horizon"]
    epochs = payload["epochs"]
    batch_size = payload["batch_size"]
    seed = payload["seed"]

    history = frame.loc[: day - pd.Timedelta(hours=1)].dropna()
    actual = frame[target].loc[day: day + pd.Timedelta(hours=horizon - 1)]

    if len(history) < window or len(actual) != horizon or actual.isna().any():
        return []

    train_values = history.to_numpy(dtype=np.float64)
    scaler = StandardScaler().fit(train_values)
    scaled = scaler.transform(train_values)
    target_idx = payload["columns"].index(target)

    x_train, y_train = make_windows(
        scaled, window, horizon, target_column=target_idx
    )
    if len(x_train) < 10:
        return []

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed + int(day.day_of_year))

    model = build_model(window, horizon, features=len(payload["columns"]))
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

    latest = train_values[-window:]
    scaled_latest = scaler.transform(latest)
    prediction_scaled = model.predict(
        scaled_latest.reshape(1, window, -1), verbose=0
    )[0]
    prediction = (
        prediction_scaled * scaler.std_[target_idx] + scaler.mean_[target_idx]
    )

    del model
    tf.keras.backend.clear_session()

    return [
        {
            "date": day.strftime("%Y-%m-%d"),
            "hour": hour,
            "actual_consumption": float(actual.iloc[hour]),
            "predicted_consumption": float(prediction[hour]),
        }
        for hour in range(horizon)
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Пространственная CNN 1D")
    parser.add_argument("--target", default=DEFAULT_TARGET_FILE)
    parser.add_argument("--regions", nargs="*", default=DEFAULT_REGION_FILES)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--start", default=str(TEST_START.date()))
    parser.add_argument("--end", default=str(TEST_END.date()))
    parser.add_argument("--max-days", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)

    if args.target not in args.regions:
        raise ValueError("Целевой регион должен входить в список --regions")

    paths = [DATA_DIR / name for name in args.regions]
    names = [Path(name).stem for name in args.regions]
    frame = load_multi_region_frame(paths, names=names).loc[TRAIN_START:]
    target = Path(args.target).stem

    dates = evaluation_dates(
        frame[target],
        test_start=args.start,
        test_end=args.end,
        horizon=FORECAST_HORIZON,
    )
    if args.max_days and args.max_days > 0:
        dates = dates[: args.max_days]
    if not dates:
        raise RuntimeError("Нет полных суток для оценки")

    print(f"Целевой регион: {target}; входных регионов: {len(names)}")
    print(f"Дней для прогноза: {len(dates)}")

    base_payload = {
        "values": frame.to_numpy(dtype=np.float32),
        "index": frame.index.to_numpy(),
        "columns": names,
        "target": target,
        "window": WINDOW_SIZE,
        "horizon": FORECAST_HORIZON,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
    }
    payloads = [{**base_payload, "day": day} for day in dates]

    rows: list[dict] = []
    if not args.sequential and args.workers > 1:
        print(f"Параллельное обучение: {args.workers} процесса(ов)")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(forecast_one_day, item) for item in payloads]
            for future in as_completed(futures):
                rows.extend(future.result())
    else:
        for number, item in enumerate(payloads, start=1):
            print(f"[{number}/{len(payloads)}] {item['day'].date()}")
            rows.extend(forecast_one_day(item))

    if not rows:
        print("Нет полных дней для оценки; predictions не создан.")
        return

    predictions = pd.DataFrame(rows).sort_values(["date", "hour"])
    save_artifacts(
        predictions,
        output_dir=args.output,
        region="Челябинская область",
        approach="spatial (all regions as inputs)",
    )
    print(f"Результаты: {args.output}")


if __name__ == "__main__":
    main()
